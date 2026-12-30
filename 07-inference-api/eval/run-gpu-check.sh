#!/usr/bin/env bash
# Run the dual-GPU 4,096-token prefill check and publish each gate as its
# own scorecard row. The dashboard API stays up so the page can stream
# each result. Only the worker is paused while the CLI uses both GPUs.
set -euo pipefail

# shellcheck source=scorecard-env.sh
source "$(cd "$(dirname "$0")" && pwd)/scorecard-env.sh"
LABEL="${ASM_SCORECARD_LABEL:-gpu-check}"
SHORT_HEX="$(od -An -tx1 -N3 /dev/urandom | tr -d ' \n')"
UNIQUE_ID="${ASM_SCORECARD_UNIQUE_ID:-$(date -u +%Y%m%dT%H%M%SZ)-${SHORT_HEX}}"
SUITE_ID="gpu-check"
RUN_ID="${ASM_SCORECARD_RUN_ID:-${SUITE_ID}-${UNIQUE_ID}}"
MODEL="${ASM_MODEL:-/home/bot/models/flash-next.asmbin}"
PLE="${ASM_PLE:-${MODEL}.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
READY_URL="${ASM_READY_URL:-http://127.0.0.1:8080/ready}"
PAUSE="${ASM_WORKER_PAUSE:-/home/bot/.local/llm-api/worker.pause}"
RUN_TIMEOUT="${ASM_GPU_CHECK_TIMEOUT:-600}"
LOG_DIR="${ASM_GPU_CHECK_LOG_DIR:-/tmp/asm-gpu-check-logs}"
HOST_CTL="$EVAL_PATH/host_ctl.py"
SCORE="$EVAL_PATH/gpu_check.py"
SERIAL_LOG="$LOG_DIR/serial.log"
SPLIT_LOG="$LOG_DIR/split.log"
SPEC="$LOG_DIR/production.json"
TESTS=(gpu-serial-token gpu-serial-speed gpu-split-token gpu-split-speed)
SERIAL_TESTS=(gpu-serial-token gpu-serial-speed)
SPLIT_TESTS=(gpu-split-token gpu-split-speed)

publish() {
  run_eval_python "$EVAL_PATH/scorecard_publish.py" \
    --suite-id "$SUITE_ID" --label "$LABEL" --unique-id "$UNIQUE_ID" --run-id "$RUN_ID" "$@"
}

health_ok() {
  curl -sf -m 3 -o /dev/null "$HEALTH_URL"
}

ready_ok() {
  curl -sf -m 3 -o /dev/null "$READY_URL"
}

resume_worker() {
  rm -f "$PAUSE"
  if ! health_ok; then
    restore_live || return 1
  fi
  local attempt
  for attempt in $(seq 1 90); do
    if ready_ok; then
      echo "worker is ready"
      return 0
    fi
    sleep 1
  done
  echo "worker did not become ready" >&2
  return 1
}

restore_live() {
  rm -f "$PAUSE"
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
  local attempt
  for attempt in $(seq 1 90); do
    if health_ok; then
      echo "port 8080 is healthy"
      return 0
    fi
    sleep 1
  done
  echo "port 8080 did not return" >&2
  return 1
}

resolve_gpu_bin() {
  if [[ -n "${ASM_GPU_BIN:-}" ]]; then
    printf '%s\n' "$ASM_GPU_BIN"
    return 0
  fi
  local engine="$HOST_ROOT/06a-qwen3.8-flash-next-cuda"
  if [[ -f "$engine/Makefile" ]]; then
    make -C "$engine" PREFILL=layered OVERLAP=1 -j"$(nproc)" \
      build/layered-overlap/flash-next-gpu >&2
    printf '%s\n' "$engine/build/layered-overlap/flash-next-gpu"
    return 0
  fi
  local production_cli="${ASM_PRODUCTION_GPU_BIN:-/home/bot/asm-opt-work/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-gpu}"
  if [[ -x "$production_cli" ]]; then
    printf '%s\n' "$production_cli"
    return 0
  fi
  echo "no GPU CLI is available for the scorecard check" >&2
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

publish_started() {
  local test_id
  for test_id in "$@"; do
    publish --kind test_started --group gpu-check --test-id "$test_id" --status running
  done
}

publish_rows() {
  local json="$1"
  shift
  local wanted=("$@")
  python3 - "$json" "${wanted[@]}" <<'PY'
import json
import sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text())
wanted = set(sys.argv[2:])
for row in rows:
    if row["test_id"] in wanted:
        print(f"{row['test_id']}\t{int(row['passed'])}\t{row['reason']}")
PY
}

publish_finished() {
  local json="$1"
  shift
  local test_id passed reason elapsed
  while IFS=$'\t' read -r test_id passed reason; do
    elapsed=$(( $(date +%s%3N) - SUITE_STARTED_MS ))
    if [[ "$passed" == 1 ]]; then
      publish --kind test_finished --group gpu-check --test-id "$test_id" \
        --status passed --reason "$reason" --elapsed-ms "$elapsed"
    else
      publish --kind test_finished --group gpu-check --test-id "$test_id" \
        --status failed --reason "$reason" --elapsed-ms "$elapsed"
      failed=1
    fi
  done < <(publish_rows "$json" "$@")
}

SUITE_STARTED_MS="$(date +%s%3N)"
publish --kind suite_started --name "GPU check" --expected-total "${#TESTS[@]}"

failed=0
mkdir -p "$LOG_DIR"
if ! GPU_BIN="$(resolve_gpu_bin)"; then
  failed=1
elif [[ ! -x "$GPU_BIN" || ! -f "$MODEL" || ! -f "$PLE" || ! -f "$HOST_CTL" ]]; then
  echo "GPU check is missing the CLI, model, PLE, or host control script" >&2
  failed=1
else
  python3 "$HOST_CTL" capture > "$SPEC"
  trap 'resume_worker || restore_live || true' EXIT
  python3 "$EVAL_PATH/gpu_pause_guard.py"
  holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
  if [[ -n "$holder" ]]; then
    echo "pausing the worker and leaving the dashboard up"
    mkdir -p "$(dirname "$PAUSE")"
    printf 'gpu-check\n' > "$PAUSE"
    python3 "$HOST_CTL" stop-workers "$holder"
  fi
  PYTHONPATH="$EVAL_PATH" python3 -c \
    'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'
  publish_started "${SERIAL_TESTS[@]}"
  run_prefill "$SERIAL_LOG" --serial-prefill || failed=1
  python3 "$SCORE" --serial "$SERIAL_LOG" --json > "$LOG_DIR/serial-results.json" || true
  publish_finished "$LOG_DIR/serial-results.json" "${SERIAL_TESTS[@]}"
  publish_started "${SPLIT_TESTS[@]}"
  run_prefill "$SPLIT_LOG" || failed=1
  python3 "$SCORE" --serial "$SERIAL_LOG" --split "$SPLIT_LOG" --json > "$LOG_DIR/results.json" || true
  publish_finished "$LOG_DIR/results.json" "${SPLIT_TESTS[@]}"
  resume_worker || failed=1
  trap - EXIT
fi

if [[ "$failed" == 0 ]]; then
  publish --kind suite_finished --status passed --reason "gpu check passed" \
    --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
  echo GPU_CHECK_DONE
  exit 0
fi
if [[ ! -f "$SERIAL_LOG" && ! -f "$SPLIT_LOG" ]]; then
  publish_started "${TESTS[@]}"
  python3 "$SCORE" --json > "$LOG_DIR/results.json" || true
  publish_finished "$LOG_DIR/results.json" "${TESTS[@]}"
fi
publish --kind suite_finished --status failed --reason "gpu check failed" \
  --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
exit 1
