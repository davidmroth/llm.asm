#!/usr/bin/env bash
# Pause 8080, replay TotalWar 3505 then 3506, then restore production.
set -uo pipefail

LOG=/home/bot/asm-cuda-719-repro
HOST_CTL=/home/bot/asm-crash-safeguards/07-inference-api/eval/host_ctl.py
LOCK=/home/bot/.local/llm-api/service.lock
HEALTH=http://127.0.0.1:8080/health
TEST_HEALTH=http://127.0.0.1:18080/health
SPEC=$LOG/production-api-3506-replay.json
API=/home/bot/.local/llm-api/releases/crash-safeguards-579c3d2/inference-api
WORKER=/home/bot/.local/llm-api/releases/crash-safeguards-579c3d2/flash-next-worker
VISION=/home/bot/.local/llm-api/releases/crash-safeguards-579c3d2/flash-next-vision
MODEL=/data/models/flash.TFLbiB/flash-next.asmbin
PLE=/home/bot/models/flash-next.asmbin.ple.bin

mkdir -p "$LOG/api-3506-replay-anchors"
exec > >(tee -a "$LOG/api-3506-replay-controller.log") 2>&1
echo "start $(date -Is)"

health_ok() {
  curl -sf -m 3 -o /dev/null "$1"
}

stop_pid() {
  local pid="$1"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    python3 "$HOST_CTL" stop "$pid" || true
  fi
}

restore_live() {
  if health_ok "$HEALTH"; then
    echo "port 8080 is healthy"
    return 0
  fi
  echo "restoring port 8080"
  if [[ -n "${TEST_PID:-}" ]]; then
    stop_pid "$TEST_PID"
  fi
  pkill -f '/flash-next-worker ' || true
  local holder
  holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
  if [[ -n "$holder" && "$holder" != "$$" ]]; then
    stop_pid "$holder"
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
      python3 "$HOST_CTL" launch "$SPEC" >> "$LOG/api-3506-replay-restore.log" 2>&1 &
    local wait
    for wait in $(seq 1 90); do
      if health_ok "$HEALTH"; then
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

echo "starting test API on 18080"
(
  cd "$LOG"
  export CUDA_VISIBLE_DEVICES=0,1 BIND_ADDR=127.0.0.1 PORT=18080
  export FLASH_NEXT_VISION_BIN="$VISION"
  export FLASH_NEXT_VISION_WEIGHTS=/home/bot/models/flash-next.asmbin.vision.bin
  export VISION_CUDA_VISIBLE_DEVICES=GPU-6e7ec59e-01b0-3106-3ad4-ee09c06f586e
  export VISION_MAX_PIXELS=2097152
  export PREFIX_DISCOVERY=1 PREFIX_ANCHORS=1 PREFIX_ANCHOR_DIR="$LOG/api-3506-replay-anchors"
  exec "$API" "$WORKER" "$MODEL" "$PLE" --dual-gpu
) > "$LOG/api-3506-replay-server.log" 2>&1 9>&- &
TEST_PID=$!
echo "test_pid=$TEST_PID"

ready=0
for _ in $(seq 1 180); do
  if health_ok "$TEST_HEALTH"; then
    ready=1
    break
  fi
  if ! kill -0 "$TEST_PID" 2>/dev/null; then
    echo "test API exited early" >&2
    tail -n 40 "$LOG/api-3506-replay-server.log" || true
    exit 1
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  echo "test API did not become healthy" >&2
  exit 1
fi

echo "replaying rebuilt requests 3505 then 3506"
set +e
timeout --kill-after=30 1800 python3 "$LOG/replay_3505_3506.py" \
  > "$LOG/api-3506-replay-client.log" 2> "$LOG/api-3506-replay-client.err" 9>&-
status=$?
set -e
echo "client_exit=$status" | tee "$LOG/api-3506-replay-status.txt"
tail -n 40 "$LOG/api-3506-replay-client.log" || true
tail -n 40 "$LOG/api-3506-replay-client.err" || true
grep -E 'CUDA|ERROR|719|999|prefix_discovery|request=' "$LOG/api-3506-replay-server.log" | tail -n 80 || true
restore_live
trap - EXIT
echo "done $(date -Is)"
