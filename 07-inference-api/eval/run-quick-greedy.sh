#!/usr/bin/env bash
# Fast 23-task greedy check. Thinking stays off. Production stays up.
set -euo pipefail

CONTAINER="${ASM_EVAL_CONTAINER:-dev-env}"
EVAL_PATH="/Users/davidroth/development/projects/asm/07-inference-api/eval"
OUT_DIR="${ASM_EVAL_OUT_DIR:-/tmp/asm-eval-runs}"
TARGET="${ASM_QUICK_TARGET:-http://ai.home.arpa:8080}"
SCORECARD_URL="${ASM_SCORECARD_URL:-http://ai.home.arpa:8080}"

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

exec docker exec -e ASM_SCORECARD_URL="$SCORECARD_URL" "$CONTAINER" python3 -u "$EVAL_PATH/quick_greedy.py" \
  --eval-dir "$EVAL_PATH" --out-dir "$OUT_DIR" \
  --target "$TARGET" --allow-idle-prod \
  "${args[@]}"
