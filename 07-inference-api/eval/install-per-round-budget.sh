#!/usr/bin/env bash
# Direct-install the API that gives each tool round a fresh thinking budget.
# Keeps the live CUDA-trace worker.
set -euo pipefail
umask 077

ROOT=/home/bot/.local/llm-api
SRC=/home/bot/asm-crash-safeguards/07-inference-api/target/release/inference-api
OLD=releases/reasoning-usage
NEW=releases/per-round-budget
HOST_CTL=/home/bot/asm-crash-safeguards/07-inference-api/eval/host_ctl.py
LOCK=$ROOT/service.lock
HEALTH=http://127.0.0.1:8080/health
EXPECTED_API=8809f17394db7e0a1fbd09b7505153eaad4714e7fca61567de97a496b736e80c
EXPECTED_WORKER=2a77db37e4476faa6a9eb3007d1f8456df307c015c65b0b63274508a48034a2f

cd "$ROOT"
exec 8>"$ROOT/deploy.lock"
if ! flock -n 8; then
  holders=$(INSTALLER_PID=$$ python3 - << 'PY'
import os
target = os.stat("/home/bot/.local/llm-api/deploy.lock")
installer = os.environ["INSTALLER_PID"]

def ancestors(pid):
    seen = set()
    current = pid
    while current and current not in seen and current != "1":
        seen.add(current)
        try:
            stat = open(f"/proc/{current}/stat").read().split()
        except OSError:
            break
        current = stat[3]
    return seen

holders = []
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    if installer in ancestors(pid) or pid == installer:
        continue
    fd_dir = f"/proc/{pid}/fd"
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        continue
    for fd in fds:
        try:
            st = os.stat(f"{fd_dir}/{fd}")
        except OSError:
            continue
        if st.st_ino == target.st_ino:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\x00", b" ").decode()
            holders.append((pid, cmd))
            break
print("\n".join(f"{pid} {cmd}" for pid, cmd in holders))
PY
) 8>&-
  live_only=1
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    case "$line" in
      *inference-api*|*flash-next-worker*) ;;
      *) live_only=0 ;;
    esac
  done <<< "$holders"
  if [[ "$live_only" -ne 1 ]]; then
    echo "Deployment already running" >&2
    echo "$holders" >&2
    exit 1
  fi
  echo "deploy.lock is held by the live server; stopping it before install"
  holder=$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)
  if [[ -n "$holder" ]]; then
    python3 "$HOST_CTL" stop "$holder"
  fi
  PYTHONPATH="$(dirname "$HOST_CTL")" python3 -c \
    'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'
  if ! flock -n 8; then
    echo "Deployment already running" >&2
    exit 1
  fi
fi

health_ok() { curl -sf -m 3 -o /dev/null "$HEALTH"; }

start_current() {
  nohup /usr/bin/flock -n -F "$LOCK" "$ROOT/run" >/dev/null 2>&1 &
  local _
  for _ in $(seq 1 90); do
    if health_ok; then
      echo "current launcher is healthy"
      return 0
    fi
    sleep 1
  done
  echo "current launcher did not return" >&2
  return 1
}

if ! health_ok; then
  trap 'start_current || true' EXIT
fi

actual=$(sha256sum "$SRC" | awk '{print $1}')
if [[ "$actual" != "$EXPECTED_API" ]]; then
  echo "api sha mismatch: $actual" >&2
  exit 1
fi
worker=$(sha256sum "$ROOT/$OLD/flash-next-worker" | awk '{print $1}')
if [[ "$worker" != "$EXPECTED_WORKER" ]]; then
  echo "worker sha mismatch: $worker" >&2
  exit 1
fi

mkdir -p "$NEW"
install -m 700 "$SRC" "$NEW/inference-api"
install -m 700 "$ROOT/$OLD/flash-next-vision" "$NEW/flash-next-vision"
install -m 700 "$ROOT/$OLD/flash-next-worker" "$NEW/flash-next-worker"
install -m 600 "$ROOT/$OLD/flash-next-worker.release.json" "$NEW/flash-next-worker.release.json"

cp -p run run.previous
python3 - << 'PY'
from pathlib import Path
run = Path("run")
text = run.read_text().replace(
    "releases/reasoning-usage",
    "releases/per-round-budget",
)
if "releases/per-round-budget/inference-api" not in text:
    raise SystemExit("run script was not updated")
if "releases/per-round-budget/flash-next-worker" not in text:
    raise SystemExit("run script lost the worker path")
run.write_text(text)
print(text)
PY
chmod 700 run
sh -n run
trap - EXIT

restore_previous() {
  echo "activation failed; restoring reasoning-usage" >&2
  cp -p run.previous run
  local holder
  holder=$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)
  if [[ -n "$holder" ]]; then
    python3 "$HOST_CTL" stop "$holder" || true
  fi
  PYTHONPATH="$(dirname "$HOST_CTL")" python3 -c \
    'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)' || true
  nohup /usr/bin/flock -n -F "$LOCK" "$ROOT/run" >/dev/null 2>&1 &
  local _
  for _ in $(seq 1 90); do
    if health_ok; then
      echo "previous launcher is healthy"
      return 0
    fi
    sleep 1
  done
  echo "previous launcher did not return" >&2
  return 1
}

holder=$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)
if [[ -n "$holder" ]]; then
  echo "stopping live server pid $holder"
  python3 "$HOST_CTL" stop "$holder"
fi
PYTHONPATH="$(dirname "$HOST_CTL")" python3 -c \
  'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'

nohup /usr/bin/flock -n -F "$LOCK" "$ROOT/run" >/tmp/per-round-budget-deploy.log 2>&1 &
ready=0
for _ in $(seq 1 90); do
  if health_ok; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  restore_previous
  exit 1
fi

echo "===LIVE==="
ps -eo pid,cmd | grep -E "inference-api|flash-next-worker" | grep -v grep
echo "===SHA==="
sha256sum "$ROOT/$NEW/inference-api" "$ROOT/$NEW/flash-next-worker"
echo "===HEALTH==="
curl -sS -m 3 -o /dev/null -w "health=%{http_code}\n" http://127.0.0.1:8080/health
curl -sS -m 3 -o /dev/null -w "ready=%{http_code}\n" http://127.0.0.1:8080/ready
curl -sS -m 3 -o /dev/null -w "models=%{http_code}\n" http://127.0.0.1:8080/v1/models
echo "===RUN==="
grep per-round-budget run
