#!/usr/bin/env bash
# Score the live coding chat on a production-shaped turn.
# This reads dashboard history and the newest prefix checkpoint.
# It does not pause the worker or take the GPUs.
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
DASHBOARD="${ASM_DASHBOARD_URL:-http://127.0.0.1:8081/dashboard/data}"

python3 "$EVAL_DIR/live_turn.py" --dashboard "$DASHBOARD"
python3 "$EVAL_DIR/worker_live_turn.py" --dashboard "$DASHBOARD"
