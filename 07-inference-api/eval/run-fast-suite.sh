#!/usr/bin/env bash
# Fail-fast quality loop. Cheap checks run first. The long 23-edit
# two-way compare stays last and runs only with --full.
set -euo pipefail

CONTAINER="${ASM_EVAL_CONTAINER:-dev-env}"
EVAL_PATH="/Users/davidroth/development/projects/asm/07-inference-api/eval"
HOST_EVAL="$(cd "$(dirname "$0")" && pwd)"
TARGET="${ASM_QUICK_TARGET:-http://ai.home.arpa:8080}"
RUN_LIVE=1
RUN_FULL=0

usage() {
  echo "usage: $0 [--skip-live] [--full] [--target URL]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --skip-live)
      RUN_LIVE=0
      shift
      ;;
    --full)
      RUN_FULL=1
      shift
      ;;
    --target)
      TARGET="$2"
      shift 2
      ;;
    *)
      usage
      exit 64
      ;;
  esac
done

RUN_ID="${ASM_SCORECARD_RUN_ID:-fast-$(date -u +%Y%m%dT%H%M%SZ)}"
publish() {
  docker exec "$CONTAINER" python3 "$EVAL_PATH/scorecard_publish.py" \
    --suite-id fast-suite --run-id "$RUN_ID" "$@"
}

publish --kind suite_started --name "Fast suite"

run_step() {
  local name="$1"
  shift
  echo "=== $name ==="
  publish --kind test_started --test-id "$name" --name "$name" --status running
  local started elapsed
  started="$(date +%s)"
  if "$@"; then
    elapsed=$(( ($(date +%s) - started) * 1000 ))
    echo "$name: pass"
    publish --kind test_finished --test-id "$name" --name "$name" --status passed --reason passed --elapsed-ms "$elapsed"
  else
    local status=$?
    elapsed=$(( ($(date +%s) - started) * 1000 ))
    echo "$name: fail ($status)"
    publish --kind test_finished --test-id "$name" --name "$name" --status failed --reason "exit $status" --elapsed-ms "$elapsed"
    publish --kind suite_finished --status failed --reason "$name failed"
    exit "$status"
  fi
}

run_step unit-tests \
  docker exec "$CONTAINER" bash -lc "cd '$EVAL_PATH' && python3 -m unittest discover -s tests -p 'test_*.py' && python3 test_prefill_replay.py"

run_step harness-ci \
  docker exec "$CONTAINER" python3 "$EVAL_PATH/run.py" --eval-dir "$EVAL_PATH" ci

if [[ "$RUN_LIVE" == 1 ]]; then
  run_step quick-greedy \
    bash "$HOST_EVAL/run-quick-greedy.sh" --target "$TARGET"
fi

if [[ "$RUN_FULL" == 1 ]]; then
  run_step greedy-2way \
    bash "$HOST_EVAL/run-greedy-2way.sh"
fi

publish --kind suite_finished --status passed --reason "fast suite passed"
echo FAST_SUITE_DONE
