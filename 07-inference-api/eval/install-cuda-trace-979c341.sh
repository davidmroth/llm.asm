#!/usr/bin/env bash
# Direct-install the instrumented layered-overlap worker. Does not pull GitHub.
set -euo pipefail
umask 077

ROOT=/home/bot/.local/llm-api
SRC=/home/bot/asm-crash-safeguards/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-worker
OLD=releases/crash-safeguards-579c3d2
NEW=releases/cuda-trace-979c341
HOST_CTL=/home/bot/asm-crash-safeguards/07-inference-api/eval/host_ctl.py
LOCK=$ROOT/service.lock
HEALTH=http://127.0.0.1:8080/health
EXPECTED=2a77db37e4476faa6a9eb3007d1f8456df307c015c65b0b63274508a48034a2f
COMMIT=979c341a6670f419621350632ddfbb0842befd48

cd "$ROOT"
exec 8>"$ROOT/deploy.lock"
if ! flock -n 8; then
  echo "Deployment already running" >&2
  exit 1
fi

actual=$(sha256sum "$SRC" | awk '{print $1}')
if [[ "$actual" != "$EXPECTED" ]]; then
  echo "worker sha mismatch: $actual" >&2
  exit 1
fi

mkdir -p "$NEW"
install -m 700 "$ROOT/$OLD/inference-api" "$NEW/inference-api"
install -m 700 "$ROOT/$OLD/flash-next-vision" "$NEW/flash-next-vision"
install -m 700 "$SRC" "$NEW/flash-next-worker"
python3 - "$NEW/flash-next-worker" "$COMMIT" << 'PY'
import hashlib, json, sys, time
from pathlib import Path
worker = Path(sys.argv[1])
manifest = {
    "sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
    "commit": sys.argv[2],
    "deployed_at_s": int(time.time()),
}
worker.with_name(worker.name + ".release.json").write_text(json.dumps(manifest) + "\n")
print(json.dumps(manifest, sort_keys=True))
PY

cp -p run run.previous
python3 - << 'PY'
from pathlib import Path
run = Path("run")
text = run.read_text().replace(
    "releases/crash-safeguards-579c3d2",
    "releases/cuda-trace-979c341",
)
if "releases/cuda-trace-979c341/flash-next-worker" not in text:
    raise SystemExit("run script was not updated")
run.write_text(text)
print(text)
PY
chmod 700 run
sh -n run

health_ok() { curl -sf -m 3 -o /dev/null "$HEALTH"; }

restore_previous() {
  echo "activation failed; restoring crash-safeguards-579c3d2" >&2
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

nohup /usr/bin/flock -n -F "$LOCK" "$ROOT/run" >/tmp/cuda-trace-deploy.log 2>&1 &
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
sha256sum "$ROOT/$NEW/flash-next-worker"
echo "===HEALTH==="
curl -sS -m 3 -o /dev/null -w "health=%{http_code}\n" http://127.0.0.1:8080/health
curl -sS -m 3 -o /dev/null -w "ready=%{http_code}\n" http://127.0.0.1:8080/ready
curl -sS -m 3 -o /dev/null -w "models=%{http_code}\n" http://127.0.0.1:8080/v1/models
echo "===RUN==="
grep cuda-trace-979c341 run
