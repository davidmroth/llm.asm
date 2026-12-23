#!/usr/bin/env bash
# Count token 196 on repeated 4,096-token reads, then isolate a two-card miss.
# Restores port 8080 on exit. Does not deploy.
set -euo pipefail

MODEL="${ASM_MODEL:-/home/bot/models/flash-next.asmbin}"
PLE="${ASM_PLE:-${MODEL}.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
RUN_TIMEOUT="${ASM_TOKEN196_TIMEOUT:-600}"
SERIAL_READS="${ASM_TOKEN196_SERIAL_READS:-6}"
SPLIT_READS="${ASM_TOKEN196_SPLIT_READS:-8}"
GPU_ONLY_READS="${ASM_TOKEN196_GPU_ONLY_READS:-4}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EVAL_DIR="$REPO_ROOT/07-inference-api/eval"
HOST_CTL="$EVAL_DIR/host_ctl.py"
SCORE="$EVAL_DIR/token196_count.py"
GPU_BIN="${ASM_GPU_BIN:-$REPO_ROOT/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-gpu}"
LOG_DIR="${ASM_TOKEN196_LOG_DIR:-/home/bot/asm-token196-logs}"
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
  shift
  echo "prefill 4096: $*"
  timeout --kill-after=30 "$RUN_TIMEOUT" "$GPU_BIN" \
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

missed() {
  local log="$1"
  ! grep -q "Cold token: 248046" "$log" || ! grep -q "First token: 248046" "$log"
}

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

serial_logs=()
split_logs=()
gpu_logs=()
serial_miss=0
split_miss=0

for i in $(seq 1 "$SERIAL_READS"); do
  log="$LOG_DIR/serial-$i.log"
  run_prefill "$log" --serial-prefill
  echo "serial $i: $(token_line "$log")"
  serial_logs+=("$log")
  if missed "$log"; then
    serial_miss=1
  fi
done

for i in $(seq 1 "$SPLIT_READS"); do
  log="$LOG_DIR/split-$i.log"
  run_prefill "$log"
  echo "split $i: $(token_line "$log")"
  split_logs+=("$log")
  if missed "$log"; then
    split_miss=1
  fi
  if ! grep -q "Warm parallel: 1" "$log"; then
    echo "split $i did not run both cards" >&2
  fi
done

if [[ "$split_miss" -eq 1 && "$serial_miss" -eq 0 ]]; then
  echo "isolating two-card miss with GPU experts only"
  for i in $(seq 1 "$GPU_ONLY_READS"); do
    log="$LOG_DIR/gpu-only-$i.log"
    run_prefill "$log" --gpu-experts-only
    echo "gpu-only $i: $(token_line "$log")"
    gpu_logs+=("$log")
  done
  echo "dumping one serial residual and one split residual"
  run_prefill "$LOG_DIR/serial-dump.log" --serial-prefill --dump-residual
  mkdir -p "$LOG_DIR/serial-dump"
  mv -f /tmp/pf-serial-split.bin /tmp/pf-serial-final.bin "$LOG_DIR/serial-dump/" 2>/dev/null || true
  run_prefill "$LOG_DIR/split-dump.log" --dump-residual
  mkdir -p "$LOG_DIR/split-dump"
  mv -f /tmp/pf-win0-split.bin /tmp/pf-win0-final.bin \
    /tmp/pf-win1-split.bin /tmp/pf-win1-final.bin \
    "$LOG_DIR/split-dump/" 2>/dev/null || true
  echo "serial dump: $(token_line "$LOG_DIR/serial-dump.log")"
  echo "split dump: $(token_line "$LOG_DIR/split-dump.log")"
fi

python3 "$SCORE" --serial "${serial_logs[@]}" --split "${split_logs[@]}" \
  ${gpu_logs[@]+--gpu-only "${gpu_logs[@]}"} | tee "$LOG_DIR/summary.txt"
echo "token 196 count finished"
