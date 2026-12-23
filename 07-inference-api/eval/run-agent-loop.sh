#!/usr/bin/env bash
# Score one production-shaped repair turn. This is the agent-loop gate.
# It does not replace the 23 greedy edits. Production is left running;
# point --endpoint at a candidate listener, not at a live chat.
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
ENDPOINT="${ASM_AGENT_LOOP_ENDPOINT:-http://127.0.0.1:18080}"
MODEL="${ASM_EVAL_MODEL:-qwen3.8-flash-next}"

usage() {
  echo "usage: $0 [--endpoint URL] [--transcript PATH] [--dashboard PATH --conversation ID]" >&2
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "${1:-}" == "--transcript" ]]; then
  python3 "$EVAL_DIR/agent_loop.py" score-transcript "$2"
  exit $?
fi

if [[ "${1:-}" == "--dashboard" ]]; then
  conversation="${4:-}"
  if [[ "${3:-}" == "--conversation" ]]; then
    python3 "$EVAL_DIR/agent_loop.py" score-dashboard "$2" --conversation "$conversation"
  else
    python3 "$EVAL_DIR/agent_loop.py" score-dashboard "$2"
  fi
  exit $?
fi

if [[ "${1:-}" == "--endpoint" ]]; then
  ENDPOINT="$2"
fi

python3 - "$EVAL_DIR" "$ENDPOINT" "$MODEL" <<'PY'
import json
import sys
from pathlib import Path

eval_dir = Path(sys.argv[1])
sys.path.insert(0, str(eval_dir))
from agent_repair import run_repair_turn

report = run_repair_turn(sys.argv[2], model=sys.argv[3])
print(json.dumps(report, indent=2))
raise SystemExit(1 if report["failures"] else 0)
PY
