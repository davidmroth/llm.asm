#!/usr/bin/env bash
# Time the 4,096-token prompt with the half schedule off, then on.
#
# Both runs use one layered-overlap binary. --serial-prefill is the unsplit
# pass. Only if both its cold and warm answers match the reference do we
# repeat without that flag. A new record requires the split warm pass to
# return token 248046 and beat 1,035.61 tok/s. Port 8080 is put back before
# the script exits. This does not deploy.
#
#   ./run-split-timing.sh
#       Copy this tree to the GPU host, build there, and run --on-host.
#
#   ./run-split-timing.sh --on-host
#       Run both reads on this machine and restore port 8080.
#
#   ./run-split-timing.sh --check-logs UNSPLIT SPLIT
#       Score two saved logs. Does not use the GPUs.
set -euo pipefail

SSH_USER="${ASM_SSH_USER:-bot}"
GPU_HOST="${ASM_GPU_HOST:-ai.home.arpa}"
REMOTE="${ASM_REMOTE_DIR:-/home/bot/asm-split-timing}"
MODEL="${ASM_MODEL:-/home/bot/models/flash-next.asmbin}"
PLE="${ASM_PLE:-${MODEL}.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
KNOWN_HOSTS="${ASM_KNOWN_HOSTS:-/tmp/known_hosts}"
RUN_TIMEOUT="${ASM_SPLIT_TIMING_TIMEOUT:-600}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EVAL_DIR="$REPO_ROOT/07-inference-api/eval"
SCORE="$EVAL_DIR/split_timing.py"
HOST_CTL="$EVAL_DIR/host_ctl.py"
GPU_BIN="$REPO_ROOT/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-gpu"
LOG_DIR="${ASM_SPLIT_TIMING_LOG_DIR:-/home/bot/asm-split-timing-logs}"
SERIAL_LOG="$LOG_DIR/unsplit.log"
SPLIT_LOG="$LOG_DIR/split.log"
SPEC="$LOG_DIR/production.json"

usage() {
  echo "usage: $0 [--on-host | --check-logs UNSPLIT SPLIT]" >&2
  echo "  --on-host              run both reads on this machine and restore port 8080" >&2
  echo "  --check-logs A B       score two saved logs and exit" >&2
  echo "  (no arguments)         copy this tree to the GPU host and run --on-host there" >&2
}

remote() {
  if [[ -n "${ASM_BOT_PASSWORD:-}" ]] && command -v sshpass >/dev/null 2>&1; then
    SSHPASS="$ASM_BOT_PASSWORD" sshpass -e ssh \
      -o StrictHostKeyChecking=yes \
      -o UserKnownHostsFile="$KNOWN_HOSTS" \
      -o PreferredAuthentications=password \
      -o PubkeyAuthentication=no \
      -o ConnectTimeout=20 \
      "${SSH_USER}@${GPU_HOST}" "$@"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=20 \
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
  mkdir -p "$LOG_DIR"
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
  run_prefill "$SERIAL_LOG" --serial-prefill
  python3 "$SCORE" --control "$SERIAL_LOG"
  run_prefill "$SPLIT_LOG"
  restore_live
  trap - EXIT
  PYTHONPATH="$EVAL_DIR" python3 "$SCORE" "$SERIAL_LOG" "$SPLIT_LOG"
}

copy_tree() {
  tar -C "$REPO_ROOT" -cf - \
    --exclude build --exclude .git --exclude __pycache__ \
    shared 06a-qwen3.8-flash-next-cuda 07-inference-api/eval \
    | remote "mkdir -p '$REMOTE' && tar -xf - -C '$REMOTE'"
}

run_from_dev_machine() {
  copy_tree
  remote "make -B -C '$REMOTE/06a-qwen3.8-flash-next-cuda' PREFILL=layered OVERLAP=1 -j\$(nproc) all"
  remote "bash '$REMOTE/07-inference-api/eval/run-split-timing.sh' --on-host"
}

main() {
  local mode="${1:-}"
  case "$mode" in
    -h|--help)
      usage
      ;;
    --on-host)
      run_on_host
      ;;
    --check-logs)
      [[ -n "${2:-}" && -n "${3:-}" ]] || { usage; exit 64; }
      PYTHONPATH="$EVAL_DIR" python3 "$SCORE" "$2" "$3"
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
