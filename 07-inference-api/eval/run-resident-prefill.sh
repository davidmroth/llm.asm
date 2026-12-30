#!/usr/bin/env bash
# On-demand two-pass Q4 resident prefill check.
#
# The cold fill is one line. The Prefill line is the same 4096-token prompt
# after those experts are already on the cards. The check passes only when
# that second line returns token 248046, is faster than 550 tok/s, and at
# least half of the expert uses were already resident.
#
#   ./run-resident-prefill.sh --check-log FILE
#       Score a saved log. Does not use the GPUs.
#
#   ./run-resident-prefill.sh
#       Build on the GPU host, run the bench, score it, and put port 8080 back.
set -euo pipefail

SSH_USER="${ASM_SSH_USER:-bot}"
GPU_HOST="${ASM_GPU_HOST:-ai.home.arpa}"
REMOTE="${ASM_REMOTE_DIR:-/home/bot/asm-strata}"
MODEL="${ASM_MODEL:-/home/bot/models/flash-next.asmbin}"
PLE="${ASM_PLE:-${MODEL}.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EVAL_DIR="$REPO_ROOT/07-inference-api/eval"
SCORE="$EVAL_DIR/resident_score.py"
HOST_CTL="$EVAL_DIR/host_ctl.py"
GPU_BIN="$REPO_ROOT/06a-qwen3.8-flash-next-cuda/build/flash-next-gpu"
LOG="$REPO_ROOT/resident-prefill.log"
SPEC="$REPO_ROOT/resident-live.json"

usage() {
  echo "usage: $0 [--check-log FILE | --on-host]" >&2
  echo "  --check-log FILE   score a saved CLI log and exit" >&2
  echo "  --on-host          run the bench on this machine and restore port 8080" >&2
  echo "  (no arguments)     copy this tree to the GPU host and run --on-host there" >&2
}

remote() {
  if [[ -n "${SSHPASS:-}" ]] && command -v sshpass >/dev/null 2>&1; then
    sshpass -e ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 \
      "${SSH_USER}@${GPU_HOST}" "$@"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=15 \
      "${SSH_USER}@${GPU_HOST}" "$@"
  fi
}

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "missing $1" >&2
    exit 2
  fi
}

health_ok() {
  curl -sf -m 3 -o /dev/null "$HEALTH_URL"
}

capture_live_spec() {
  python3 "$HOST_CTL" capture > "$SPEC"
}

stop_live_server() {
  local holder
  holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
  if [[ -z "$holder" ]]; then
    return 0
  fi
  echo "stopping the live server on port 8080"
  python3 "$HOST_CTL" stop "$holder"
}

wait_for_idle_gpus() {
  PYTHONPATH="$EVAL_DIR" python3 -c \
    'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'
}

run_prefill_bench() {
  echo "resident prefill: 4096 tokens, serial, auto cache"
  "$GPU_BIN" \
    -m "$MODEL" --ple "$PLE" \
    --dual-gpu --serial-prefill \
    -c 8192 --bench-prefill 4096 -n 1 \
    >"$LOG" 2>&1
}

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

run_on_host() {
  require_file "$GPU_BIN"
  require_file "$MODEL"
  require_file "$PLE"
  require_file "$HOST_CTL"
  require_file "$SCORE"
  python3 "$EVAL_DIR/gpu_pause_guard.py"
  capture_live_spec
  trap restore_live EXIT
  exec 9>"$LOCK"
  stop_live_server
  if ! flock -w 30 9; then
    echo "service lock busy" >&2
    exit 1
  fi
  wait_for_idle_gpus
  run_prefill_bench
  restore_live
  trap - EXIT
  python3 "$SCORE" "$LOG"
}

copy_tree() {
  tar -C "$REPO_ROOT" -cf - \
    --exclude build --exclude .git --exclude __pycache__ \
    shared 06a-qwen3.8-flash-next-cuda 07-inference-api/eval \
    | remote "mkdir -p '$REMOTE' && tar -xf - -C '$REMOTE'"
}

run_from_dev_machine() {
  copy_tree
  remote "make -C '$REMOTE/06a-qwen3.8-flash-next-cuda' -j\$(nproc) all"
  remote "bash '$REMOTE/07-inference-api/eval/run-resident-prefill.sh' --on-host"
}

main() {
  local mode="${1:-}"
  case "$mode" in
    -h|--help)
      usage
      ;;
    --check-log)
      [[ -n "${2:-}" ]] || { usage; exit 64; }
      python3 "$SCORE" "$2"
      ;;
    --on-host)
      run_on_host
      ;;
    "")
      run_from_dev_machine
      ;;
    *)
      usage
      exit 64
      ;;
  esac
}

main "$@"
