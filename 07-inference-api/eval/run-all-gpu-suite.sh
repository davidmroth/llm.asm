#!/usr/bin/env bash
# Run the current GPU answer, prefill, decode, and worker-chunk checks.
# Production is restored before this script exits. This does not deploy.
set -uo pipefail

ROOT="${ASM_ALL_TESTS_ROOT:-/home/bot/asm-all-tests}"
LOG="${ASM_ALL_TESTS_LOG:-/home/bot/asm-all-tests-logs}"
EVAL="$ROOT/07-inference-api/eval"
HOST_CTL="$EVAL/host_ctl.py"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
SPEC="$LOG/production.json"

mkdir -p "$LOG"
python3 "$HOST_CTL" capture > "$SPEC"

health_ok() {
  curl -sf -m 3 -o /dev/null "$HEALTH_URL"
}

restore_live() {
  if health_ok; then
    echo "port 8080 is healthy"
    return 0
  fi
  echo "restoring port 8080"
  local holder
  holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
  if [[ -n "$holder" ]]; then
    python3 "$HOST_CTL" stop "$holder" || true
  fi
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

trap restore_live EXIT

run_step() {
  local name="$1"
  shift
  echo "=== $name ==="
  if "$@" >"$LOG/${name}.txt" 2>&1; then
    echo "$name: pass"
    echo pass >"$LOG/${name}.status"
  else
    local status=$?
    echo "$name: fail ($status)"
    echo "fail $status" >"$LOG/${name}.status"
  fi
  restore_live || true
}

run_step split-timing \
  env ASM_SPLIT_TIMING_LOG_DIR="$LOG/split" \
  bash "$EVAL/run-split-timing.sh" --on-host

run_step prefill-timing \
  env ASM_PREFILL_CHUNK_LOG_DIR="$LOG/prefill" \
  bash "$EVAL/run-prefill-final-timing.sh"

run_step decode-timing \
  env ASM_DECODE_TIMING_LOG_DIR="$LOG/decode" \
  bash "$EVAL/run-decode-timing.sh" --on-host

run_step worker-chunk \
  env ASM_WORKER_CHUNK_LOG_DIR="$LOG/worker" \
  bash "$EVAL/run-worker-chunk-check.sh"

echo GPU_SUITE_DONE
