#!/usr/bin/env bash
# Capture the production API framed prompts for TotalWar 3505 and 3506.
# This uses a stub worker, so port 8080 stays up.
set -uo pipefail

LOG=/home/bot/asm-cuda-719-repro
API=/home/bot/.local/llm-api/releases/crash-safeguards-579c3d2/inference-api
WORKER=$LOG/capture_framed_worker.py
MODEL=/data/models/flash.TFLbiB/flash-next.asmbin
PLE=/home/bot/models/flash-next.asmbin.ple.bin
TEST_HEALTH=http://127.0.0.1:18080/health

mkdir -p "$LOG"
exec > >(tee -a "$LOG/capture-framed-controller.log") 2>&1
echo "start $(date -Is)"

if curl -sf -m 3 -o /dev/null "$TEST_HEALTH"; then
  echo "port 18080 is already in use" >&2
  exit 1
fi

cleanup() {
  if [[ -n "${TEST_PID:-}" ]] && kill -0 "$TEST_PID" 2>/dev/null; then
    kill "$TEST_PID" 2>/dev/null || true
    wait "$TEST_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "starting capture API on 18080"
(
  cd "$LOG"
  export BIND_ADDR=127.0.0.1 PORT=18080 PREFIX_DISCOVERY=1 PREFIX_CACHE=1
  export FRAMED_CAPTURE_DIR="$LOG"
  unset FLASH_NEXT_VISION_BIN FLASH_NEXT_VISION_WEIGHTS
  exec "$API" "$WORKER" "$MODEL" "$PLE" --dual-gpu
) > "$LOG/capture-framed-server.log" 2>&1 &
TEST_PID=$!
echo "test_pid=$TEST_PID"

ready=0
for _ in $(seq 1 60); do
  if curl -sf -m 3 -o /dev/null "$TEST_HEALTH"; then
    ready=1
    break
  fi
  if ! kill -0 "$TEST_PID" 2>/dev/null; then
    echo "capture API exited early" >&2
    tail -n 40 "$LOG/capture-framed-server.log" || true
    exit 1
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  echo "capture API did not become healthy" >&2
  tail -n 40 "$LOG/capture-framed-server.log" || true
  exit 1
fi

python3 "$LOG/capture_framed_prompts.py"
status=$?
echo "capture_exit=$status"
echo "done $(date -Is)"
exit "$status"
