#!/usr/bin/env bash
# Pause 8080, trace the 3505 framed worker path, then restore production.
set -uo pipefail

LOG=/home/bot/asm-cuda-719-repro
HOST_CTL=/home/bot/asm-crash-safeguards/07-inference-api/eval/host_ctl.py
LOCK=/home/bot/.local/llm-api/service.lock
HEALTH=http://127.0.0.1:8080/health
SPEC=$LOG/production-debug-3505.json

exec > >(tee -a "$LOG/debug-3505-controller.log") 2>&1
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
    python3 "$HOST_CTL" launch "$SPEC" >> "$LOG/debug-3505-restore.log" 2>&1 &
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
timeout --kill-after=15 240 python3 "$LOG/debug_force_3505.py" \
  > "$LOG/debug-3505-client.log" 2> "$LOG/debug-3505-client.err"
status=$?
set -e
echo "client_exit=$status"
cat "$LOG/debug-3505-client.log" || true
cat "$LOG/debug-3505-client.err" || true
tail -n 20 "$LOG/worker-debug-3505.log" || true
restore_live
trap - EXIT
echo "done $(date -Is)"
