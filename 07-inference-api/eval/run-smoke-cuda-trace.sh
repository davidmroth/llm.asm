#!/usr/bin/env bash
# Pause 8080, smoke-test the instrumented worker, then restore production.
set -uo pipefail

LOG=/home/bot/asm-cuda-719-repro
HOST_CTL=/home/bot/asm-crash-safeguards/07-inference-api/eval/host_ctl.py
LOCK=/home/bot/.local/llm-api/service.lock
HEALTH=http://127.0.0.1:8080/health
SPEC=$LOG/production-smoke-cuda-trace.json

exec > >(tee -a "$LOG/smoke-cuda-trace-controller.log") 2>&1
echo "start $(date -Is)"

health_ok() { curl -sf -m 3 -o /dev/null "$HEALTH"; }

restore_live() {
  if health_ok; then
    echo "port 8080 is healthy"
    return 0
  fi
  echo "restoring port 8080"
  pkill -f '/flash-next-worker ' || true
  local holder
  holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
  if [[ -n "$holder" ]]; then
    python3 "$HOST_CTL" stop "$holder" || true
  fi
  flock -u 9 2>/dev/null || true
  PYTHONPATH="$(dirname "$HOST_CTL")" python3 -c \
    'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)' || true
  if [[ ! -f "$SPEC" ]]; then
    echo "no captured production spec" >&2
    return 1
  fi
  nohup /usr/bin/flock -n -F "$LOCK" \
    python3 "$HOST_CTL" launch "$SPEC" >> "$LOG/smoke-cuda-trace-restore.log" 2>&1 &
  for _ in $(seq 1 90); do
    if health_ok; then
      echo "port 8080 is healthy"
      return 0
    fi
    sleep 1
  done
  echo "port 8080 did not return" >&2
  return 1
}

python3 "$HOST_CTL" capture > "$SPEC"
trap restore_live EXIT
exec 9>"$LOCK"
holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
if [[ -n "$holder" ]]; then
  echo "stopping live server pid $holder"
  python3 "$HOST_CTL" stop "$holder"
fi
if ! flock -w 30 9; then
  echo "service lock busy" >&2
  exit 1
fi
PYTHONPATH="$(dirname "$HOST_CTL")" python3 -c \
  'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'

set +e
timeout --kill-after=15 180 python3 "$LOG/smoke_cuda_trace.py"
status=$?
set -e
echo "client_exit=$status"
tail -n 20 "$LOG/smoke-cuda-trace.log" || true
restore_live
trap - EXIT
echo "done $(date -Is)"
exit "$status"
