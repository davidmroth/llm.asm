#!/usr/bin/env bash
# Fast 23-task greedy check. Thinking stays off. Production stays up.
set -euo pipefail

# shellcheck source=scorecard-env.sh
source "$(cd "$(dirname "$0")" && pwd)/scorecard-env.sh"
OUT_DIR="${ASM_EVAL_OUT_DIR:-/tmp/asm-eval-runs}"
TARGET="${ASM_QUICK_TARGET:-http://127.0.0.1:8080}"

usage() {
  echo "usage: $0 [--target URL] [--record-baseline] [--no-fail-fast] [--suite-id ID] [--label NAME] [--unique-id ID] [--run-id ID] [--group NAME] [--no-suite-events] [--expected-total N]" >&2
}

args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --target)
      TARGET="$2"
      shift 2
      ;;
    --suite-id|--label|--unique-id|--run-id|--group|--expected-total)
      args+=("$1" "$2")
      shift 2
      ;;
    --record-baseline|--no-fail-fast|--allow-idle-prod|--no-suite-events)
      args+=("$1")
      shift
      ;;
    *)
      usage
      exit 64
      ;;
  esac
done

if [[ ${#args[@]} -eq 0 ]]; then
  run_eval_python "$EVAL_PATH/quick_greedy.py" \
    --eval-dir "$EVAL_PATH" --out-dir "$OUT_DIR" \
    --target "$TARGET" --allow-idle-prod
else
  run_eval_python "$EVAL_PATH/quick_greedy.py" \
    --eval-dir "$EVAL_PATH" --out-dir "$OUT_DIR" \
    --target "$TARGET" --allow-idle-prod \
    "${args[@]}"
fi
