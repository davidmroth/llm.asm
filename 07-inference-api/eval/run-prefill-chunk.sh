#!/usr/bin/env bash
# Check the larger prefill chunk on the GPU host and restore port 8080.
#
# One-piece 4,096 first. Split 4,096 only if that answer is 248046.
# An 8,192 split read runs only after both 4,096 answers match.
# This does not deploy.
set -euo pipefail

MODEL="${ASM_MODEL:-/home/bot/models/flash-next.asmbin}"
PLE="${ASM_PLE:-${MODEL}.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
RUN_TIMEOUT="${ASM_PREFILL_CHUNK_TIMEOUT:-600}"
READS="${ASM_PREFILL_READS:-1}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EVAL_DIR="$REPO_ROOT/07-inference-api/eval"
HOST_CTL="$EVAL_DIR/host_ctl.py"
GPU_BIN="$REPO_ROOT/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-gpu"
WORKER_BIN="$(dirname "$GPU_BIN")/flash-next-worker"
LOG_DIR="${ASM_PREFILL_CHUNK_LOG_DIR:-/home/bot/asm-prefill-chunk-logs}"
SPEC="$LOG_DIR/production.json"

health_ok() {
  curl -sf -m 3 -o /dev/null "$HEALTH_URL"
}

restore_live() {
  if health_ok; then
    echo "port 8080 is healthy"
    return 0
  fi
  if [[ ! -f "$SPEC" ]]; then
    echo "port 8080 is down and no captured server was saved" >&2
    return 1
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

run_prefill() {
  local log="$1"
  local tokens="$2"
  shift 2
  echo "prefill ${tokens}: $*"
  timeout --kill-after=30 "$RUN_TIMEOUT" "$GPU_BIN" \
    -m "$MODEL" --ple "$PLE" \
    --dual-gpu "$@" \
    -c 8192 --bench-prefill "$tokens" -n 1 \
    >"$log" 2>&1
}

check_reads() {
  local schedule="$1" tokens="$2" count="$3" index log
  shift 3
  for ((index=1; index<=count; index++)); do
    log="$LOG_DIR/$schedule-$tokens.log"
    if ((count > 1)); then
      log="$LOG_DIR/$schedule-$tokens-$index.log"
    fi
    run_prefill "$log" "$tokens" "$@"
    python3 "$EVAL_DIR/token196_count.py" --require-chunk "$tokens" "--$schedule" "$log"
  done
}

if ! ((READS > 0)) || [[ ! -x "$GPU_BIN" || ! -x "$WORKER_BIN" ]]; then
  echo "A positive read count and built CLI and worker are required" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"
python3 "$HOST_CTL" capture > "$SPEC"
trap restore_live EXIT
exec 9>"$LOCK"
holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
if [[ -n "$holder" ]]; then
  echo "stopping the live server on port 8080"
  python3 "$HOST_CTL" stop "$holder"
fi
if ! flock -w 30 9; then
  echo "service lock busy" >&2
  exit 1
fi
PYTHONPATH="$EVAL_DIR" python3 -c \
  'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'

timeout 60 python3 "$REPO_ROOT/shared/cuda/kernels/test_qsa_order.py"
check_reads serial 4096 "$READS" --serial-prefill
check_reads split 4096 "$READS"
check_reads split 8192 "$READS"
(
  LOG_DIR="$LOG_DIR/gpu-only"
  mkdir -p "$LOG_DIR"
  check_reads serial 4096 "$READS" --serial-prefill --gpu-experts-only
  check_reads split 4096 "$READS" --gpu-experts-only
)
python3 "$REPO_ROOT/shared/cuda/test_worker_prefill.py" "$WORKER_BIN" "$MODEL" "$PLE"

echo "chunk check finished"
