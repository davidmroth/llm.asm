#!/usr/bin/env bash
# Isolate token 196 after the count showed both one-card and two-card misses.
# GPU-only turns the CPU specialist path off. The pre-chunk binary checks
# whether the prompt-sized candidate introduced the miss. Restores port 8080.
set -euo pipefail

MODEL="${ASM_MODEL:-/home/bot/models/flash-next.asmbin}"
PLE="${ASM_PLE:-${MODEL}.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
RUN_TIMEOUT="${ASM_TOKEN196_TIMEOUT:-600}"
READS="${ASM_TOKEN196_ISOLATE_READS:-4}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EVAL_DIR="$REPO_ROOT/07-inference-api/eval"
HOST_CTL="$EVAL_DIR/host_ctl.py"
SCORE="$EVAL_DIR/token196_count.py"
GPU_BIN="${ASM_GPU_BIN:-$REPO_ROOT/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-gpu}"
CLEAN_BIN="${ASM_TOKEN196_CLEAN_BIN:-/home/bot/asm-prefill-clean/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-gpu}"
LOG_DIR="${ASM_TOKEN196_ISOLATE_LOG_DIR:-/home/bot/asm-token196-isolate-logs}"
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
  local bin="$1"
  local log="$2"
  shift 2
  echo "prefill 4096 $(basename "$(dirname "$bin")"): $*"
  timeout --kill-after=30 "$RUN_TIMEOUT" "$bin" \
    -m "$MODEL" --ple "$PLE" \
    --dual-gpu "$@" \
    -c 8192 --bench-prefill 4096 -n 1 \
    >"$log" 2>&1
}

token_line() {
  local log="$1"
  local cold warm
  cold="$(grep -E '^Cold token:' "$log" | awk '{print $3}' || true)"
  warm="$(grep -E '^First token:' "$log" | awk '{print $3}' || true)"
  echo "cold ${cold:-missing} warm ${warm:-missing}"
}

if [[ ! -x "$GPU_BIN" ]]; then
  echo "missing candidate binary $GPU_BIN" >&2
  exit 1
fi
if [[ ! -x "$CLEAN_BIN" ]]; then
  echo "missing pre-chunk binary $CLEAN_BIN" >&2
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

gpu_serial=()
gpu_split=()
clean_serial=()

for i in $(seq 1 "$READS"); do
  log="$LOG_DIR/gpu-serial-$i.log"
  run_prefill "$GPU_BIN" "$log" --serial-prefill --gpu-experts-only
  echo "gpu-serial $i: $(token_line "$log")"
  gpu_serial+=("$log")
done

for i in $(seq 1 "$READS"); do
  log="$LOG_DIR/gpu-split-$i.log"
  run_prefill "$GPU_BIN" "$log" --gpu-experts-only
  echo "gpu-split $i: $(token_line "$log")"
  gpu_split+=("$log")
done

for i in $(seq 1 "$READS"); do
  log="$LOG_DIR/clean-serial-$i.log"
  run_prefill "$CLEAN_BIN" "$log" --serial-prefill
  echo "clean-serial $i: $(token_line "$log")"
  clean_serial+=("$log")
done

echo "dumping one candidate serial residual"
run_prefill "$GPU_BIN" "$LOG_DIR/serial-dump.log" --serial-prefill --dump-residual
mkdir -p "$LOG_DIR/serial-dump"
mv -f /tmp/pf-serial-split.bin /tmp/pf-serial-final.bin "$LOG_DIR/serial-dump/" 2>/dev/null || true
echo "serial dump: $(token_line "$LOG_DIR/serial-dump.log")"

python3 "$SCORE" --serial "${clean_serial[@]}" --gpu-only "${gpu_serial[@]}" \
  | tee "$LOG_DIR/summary.txt"
python3 "$SCORE" --split "${gpu_split[@]}" | tee -a "$LOG_DIR/summary.txt"
echo "token 196 isolate finished"
