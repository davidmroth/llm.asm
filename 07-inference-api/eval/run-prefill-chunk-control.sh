#!/usr/bin/env bash
# Compare one split 4,096-token read on the previous interface binary
# and the chunk candidate. Restores port 8080. Does not deploy.
set -euo pipefail

MODEL="${ASM_MODEL:-/home/bot/models/flash-next.asmbin}"
PLE="${ASM_PLE:-${MODEL}.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
HOST_CTL="$EVAL_DIR/host_ctl.py"
LOG_DIR="${ASM_PREFILL_CHUNK_LOG_DIR:-/home/bot/asm-prefill-chunk-logs}"
SPEC="$LOG_DIR/production.json"
CONTROL_BIN="${ASM_CONTROL_BIN:-/home/bot/asm-prefill-iface/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-gpu}"
CANDIDATE_BIN="${ASM_CANDIDATE_BIN:-/home/bot/asm-prefill-chunk/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-gpu}"

health_ok() { curl -sf -m 3 -o /dev/null "$HEALTH_URL"; }

restore_live() {
  if health_ok; then
    echo "port 8080 is healthy"
    return 0
  fi
  echo "restoring port 8080"
  flock -u 9 2>/dev/null || true
  nohup /usr/bin/flock -n -F "$LOCK" \
    python3 "$HOST_CTL" launch "$SPEC" >/dev/null 2>&1 &
  local _attempt
  for _attempt in $(seq 1 90); do
    if health_ok; then
      echo "port 8080 is healthy"
      return 0
    fi
    sleep 1
  done
  echo "port 8080 did not return" >&2
  return 1
}

run_split() {
  local bin="$1"
  local log="$2"
  timeout --kill-after=30 600 "$bin" \
    -m "$MODEL" --ple "$PLE" --dual-gpu \
    -c 8192 --bench-prefill 4096 -n 1 \
    >"$log" 2>&1
}

mkdir -p "$LOG_DIR"
python3 "$HOST_CTL" capture > "$SPEC"
trap restore_live EXIT
exec 9>"$LOCK"
holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
if [[ -n "$holder" ]]; then
  python3 "$HOST_CTL" stop "$holder"
fi
flock -w 30 9
PYTHONPATH="$EVAL_DIR" python3 -c \
  'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'

echo "control split 4096"
run_split "$CONTROL_BIN" "$LOG_DIR/control-split-4096.log"
echo "candidate split 4096"
run_split "$CANDIDATE_BIN" "$LOG_DIR/candidate-split-4096.log"
echo "control check finished"
