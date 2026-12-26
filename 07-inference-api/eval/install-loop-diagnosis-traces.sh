#!/usr/bin/env bash
# Direct-install the API that records opt-in loop-diagnosis traces.
# Keeps the live per-round-budget worker.
set -euo pipefail
umask 077

ROOT=/home/bot/.local/llm-api
SRC=/home/bot/asm-crash-safeguards/07-inference-api/target/release/inference-api
OLD_API=releases/tool-calling-length-stall
OLD_WORKER=releases/per-round-budget
NEW=releases/loop-diagnosis-traces
HOST_CTL=/home/bot/asm-crash-safeguards/07-inference-api/eval/host_ctl.py
LOCK=$ROOT/service.lock
HEALTH=http://127.0.0.1:8080/health
EXPECTED_API=bb26a4a4cc6436c31372954da2a660543acb1c73066b852cc519666d95b20371
EXPECTED_WORKER=2a77db37e4476faa6a9eb3007d1f8456df307c015c65b0b63274508a48034a2f
TRACE_DIR=$ROOT/tool-traces

cd "$ROOT"
health_ok() { curl -sf -m 3 -o /dev/null "$HEALTH"; }

actual=$(sha256sum "$SRC" | awk '{print $1}')
if [[ "$actual" != "$EXPECTED_API" ]]; then
  echo "api sha mismatch: $actual" >&2
  exit 1
fi
worker=$(sha256sum "$ROOT/$OLD_WORKER/flash-next-worker" | awk '{print $1}')
if [[ "$worker" != "$EXPECTED_WORKER" ]]; then
  echo "worker sha mismatch: $worker" >&2
  exit 1
fi

mkdir -p "$NEW" "$TRACE_DIR"
chmod 700 "$TRACE_DIR"
install -m 700 "$SRC" "$NEW/inference-api"
install -m 700 "$ROOT/$OLD_WORKER/flash-next-vision" "$NEW/flash-next-vision"
install -m 700 "$ROOT/$OLD_WORKER/flash-next-worker" "$NEW/flash-next-worker"
if [[ -f "$ROOT/$OLD_WORKER/flash-next-worker.release.json" ]]; then
  install -m 600 "$ROOT/$OLD_WORKER/flash-next-worker.release.json" "$NEW/flash-next-worker.release.json"
fi

cp -p run run.previous
python3 - << 'PY'
from pathlib import Path
run = Path("run")
text = run.read_text()
text = text.replace(
    "releases/tool-calling-length-stall/inference-api",
    "releases/loop-diagnosis-traces/inference-api",
)
text = text.replace(
    "export FLASH_NEXT_VISION_BIN=./releases/per-round-budget/flash-next-vision",
    "export FLASH_NEXT_VISION_BIN=./releases/loop-diagnosis-traces/flash-next-vision",
)
if "releases/loop-diagnosis-traces/inference-api" not in text:
    raise SystemExit("run script was not updated")
if "releases/per-round-budget/flash-next-worker" not in text:
    raise SystemExit("run script lost the live worker path")
flags = [
    "export ASM_TRACE_CONVERSATION=01a2a420-136a-7043-a505-e5335c358e19",
    "export ASM_TOOL_TRACE_DIR=/home/bot/.local/llm-api/tool-traces",
    "export ASM_TRACE_SCORES=1",
]
lines = []
for line in text.splitlines():
    if any(line.startswith(flag.split("=", 1)[0] + "=") for flag in flags):
        continue
    lines.append(line)
text = "\n".join(lines) + "\n"
needle = "exec ./releases/loop-diagnosis-traces/inference-api"
if needle not in text:
    raise SystemExit("run script missing new api exec")
text = text.replace(needle, "\n".join(flags) + "\n" + needle)
if not text.endswith("\n"):
    text += "\n"
run.write_text(text)
print(text)
PY
chmod 700 run
sh -n run

restore_previous() {
  echo "activation failed; restoring tool-calling-length-stall" >&2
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

nohup /usr/bin/flock -n -F "$LOCK" "$ROOT/run" >/tmp/loop-diagnosis-traces-deploy.log 2>&1 &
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
sha256sum "$ROOT/$NEW/inference-api" "$ROOT/$OLD_WORKER/flash-next-worker"
echo "===HEALTH==="
curl -sS -m 3 -o /dev/null -w "health=%{http_code}\n" http://127.0.0.1:8080/health
curl -sS -m 3 -o /dev/null -w "ready=%{http_code}\n" http://127.0.0.1:8080/ready
curl -sS -m 3 -o /dev/null -w "models=%{http_code}\n" http://127.0.0.1:8080/v1/models
echo "===RUN==="
grep -E "loop-diagnosis-traces|per-round-budget/flash-next-worker|ASM_TRACE" run
echo "===ENV==="
pid=$(ps -eo pid,cmd | awk '/releases\/loop-diagnosis-traces\/inference-api/ && !/awk/ {print $1; exit}')
tr '\0' '\n' < /proc/$pid/environ | grep -E '^ASM_TRACE|^ASM_TOOL_TRACE'
echo "===TRACE_DIR==="
ls -ld "$TRACE_DIR"
