#!/usr/bin/env bash
set -euo pipefail

# Single Docker entry point for ASM Flash Next evaluation: ci | score | diagnose | compare
# Runs inside the dev-env container (which has python3, docker CLI, and SSH keys configured).

if [ "$#" -lt 1 ]; then
  echo "usage: $0 {ci|score|diagnose|compare} [args...]" >&2
  exit 64
fi

CONTAINER="${ASM_EVAL_CONTAINER:-dev-env}"
EVAL_PATH="/Users/davidroth/development/projects/asm/07-inference-api/eval"
OUT_DIR="${ASM_EVAL_OUT_DIR:-/tmp/asm-eval-runs}"

exec docker exec "$CONTAINER" python3 "$EVAL_PATH/run.py" --eval-dir "$EVAL_PATH" --out-dir "$OUT_DIR" "$@"
