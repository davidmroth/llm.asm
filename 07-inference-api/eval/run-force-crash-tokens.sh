#!/usr/bin/env bash
# Pause 8080, force the saved 3506 thinking tokens through the worker, restore 8080.
set -uo pipefail

LOG=/home/bot/asm-cuda-719-repro
HOST_CTL=/home/bot/asm-crash-safeguards/07-inference-api/eval/host_ctl.py
LOCK=/home/bot/.local/llm-api/service.lock
HEALTH=http://127.0.0.1:8080/health
SPEC=$LOG/production-force-crash.json

mkdir -p "$LOG"
exec > >(tee -a "$LOG/force-crash-controller.log") 2>&1
echo "start $(date -Is)"

health_ok() {
  curl -sf -m 3 -o /dev/null "$HEALTH"
}

restore_live() {
  if health_ok; then
    echo "port 8080 is healthy"
    return 0
  fi
  echo "restoring port 8080"
  pkill -f '/flash-next-worker ' || true
  pkill -f 'worker_force_crash_tokens.py' || true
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
  local attempt
  for attempt in 1 2 3; do
    nohup /usr/bin/flock -n -F "$LOCK" \
      python3 "$HOST_CTL" launch "$SPEC" >> "$LOG/force-crash-restore.log" 2>&1 &
    local wait
    for wait in $(seq 1 90); do
      if health_ok; then
        echo "port 8080 is healthy"
        return 0
      fi
      sleep 1
    done
    echo "restore attempt $attempt did not become healthy"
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

echo "forcing saved 3506 thinking tokens"
set +e
timeout --kill-after=30 1200 python3 "$LOG/worker_force_crash_tokens.py" \
  > "$LOG/force-crash-client.log" 2> "$LOG/force-crash-client.err"
status=$?
set -e
echo "client_exit=$status" | tee "$LOG/force-crash-status.txt"
tail -n 40 "$LOG/force-crash-client.log" || true
tail -n 40 "$LOG/force-crash-client.err" || true
tail -n 40 "$LOG/worker-force-crash.log" || true
grep -E 'CUDA|719|ERROR|illegal|launch' "$LOG/worker-force-crash.log" || true
restore_live
trap - EXIT
echo "done $(date -Is)"
