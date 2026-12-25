#!/usr/bin/env bash
# Score the original 23 greedy edits on the live worker and publish each task.
# Production stays up. This suite occupies the GPUs, so it is not launched
# from the scorecard Run button.
set -euo pipefail

# shellcheck source=scorecard-env.sh
source "$(cd "$(dirname "$0")" && pwd)/scorecard-env.sh"
TARGET="${ASM_QUICK_TARGET:-http://ai.home.arpa:8080}"
LABEL="${ASM_SCORECARD_LABEL:-greedy-23}"
SHORT_HEX="$(od -An -tx1 -N3 /dev/urandom | tr -d ' \n')"
UNIQUE_ID="${ASM_SCORECARD_UNIQUE_ID:-$(date -u +%Y%m%dT%H%M%SZ)-${SHORT_HEX}}"
SUITE_ID="greedy-23"
RUN_ID="${ASM_SCORECARD_RUN_ID:-${SUITE_ID}-${UNIQUE_ID}}"
OUT_DIR="${ASM_EVAL_OUT_DIR:-/tmp/asm-eval-runs}"

usage() {
  echo "usage: $0 [--target URL] [--label NAME]" >&2
}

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
    --label)
      LABEL="$2"
      shift 2
      ;;
    *)
      usage
      exit 64
      ;;
  esac
done

run_eval_python "$EVAL_PATH/run.py" \
  --eval-dir "$EVAL_PATH" \
  --out-dir "$OUT_DIR" \
  score \
  --target "$TARGET" \
  --allow-idle-prod \
  --regime greedy \
  --suite-id "$SUITE_ID" \
  --label "$LABEL" \
  --unique-id "$UNIQUE_ID" \
  --run-id "$RUN_ID"
