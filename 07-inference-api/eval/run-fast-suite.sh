#!/usr/bin/env bash
# Fail-fast quality loop. Cheap checks run first. The long 23-edit
# two-way compare stays last and runs only with --full.
set -euo pipefail

CONTAINER="${ASM_EVAL_CONTAINER:-dev-env}"
EVAL_PATH="/Users/davidroth/development/projects/asm/07-inference-api/eval"
HOST_EVAL="$(cd "$(dirname "$0")" && pwd)"
TARGET="${ASM_QUICK_TARGET:-http://ai.home.arpa:8080}"
SCORECARD_URL="${ASM_SCORECARD_URL:-http://ai.home.arpa:8080}"
LABEL="${ASM_SCORECARD_LABEL:-baseline}"
RUN_LIVE=1
RUN_FULL=0

usage() {
  echo "usage: $0 [--skip-live] [--full] [--target URL] [--label NAME]" >&2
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

SHORT_HEX="$(od -An -tx1 -N3 /dev/urandom | tr -d ' \n')"
UNIQUE_ID="${ASM_SCORECARD_UNIQUE_ID:-$(date -u +%Y%m%dT%H%M%SZ)-${SHORT_HEX}}"
SUITE_ID="fast-suite"
RUN_ID="${ASM_SCORECARD_RUN_ID:-${SUITE_ID}-${LABEL}-${UNIQUE_ID}}"
EXPECTED_TOTAL=2
if [[ "$RUN_LIVE" == 1 ]]; then
  EXPECTED_TOTAL=$((EXPECTED_TOTAL + 23))
fi
if [[ "$RUN_FULL" == 1 ]]; then
  EXPECTED_TOTAL=$((EXPECTED_TOTAL + 1))
fi

SUITE_STARTED_MS="$(date +%s%3N)"
publish() {
  docker exec -e ASM_SCORECARD_URL="$SCORECARD_URL" "$CONTAINER" python3 "$EVAL_PATH/scorecard_publish.py" \
    --suite-id "$SUITE_ID" --label "$LABEL" --unique-id "$UNIQUE_ID" --run-id "$RUN_ID" "$@"
}

publish --kind suite_started --name "Fast suite" --expected-total "$EXPECTED_TOTAL"

run_step() {
  local group="$1"
  local name="$2"
  shift 2
  echo "=== $name ==="
  publish --kind test_started --group "$group" --test-id "$name" --name "$name" --status running
  local started elapsed
  started="$(date +%s%3N)"
  if "$@"; then
    elapsed=$(( $(date +%s%3N) - started ))
    echo "$name: pass"
    publish --kind test_finished --group "$group" --test-id "$name" --name "$name" --status passed --reason passed --elapsed-ms "$elapsed"
  else
    local status=$?
    elapsed=$(( $(date +%s%3N) - started ))
    echo "$name: fail ($status)"
    publish --kind test_finished --group "$group" --test-id "$name" --name "$name" --status failed --reason "exit $status" --elapsed-ms "$elapsed"
    publish --kind suite_finished --status failed --reason "$name failed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
    exit "$status"
  fi
}

run_step checks unit-tests \
  docker exec "$CONTAINER" bash -lc "cd '$EVAL_PATH' && python3 -m unittest discover -s tests -p 'test_*.py' && python3 test_prefill_replay.py"

run_step checks harness-ci \
  docker exec "$CONTAINER" python3 "$EVAL_PATH/run.py" --eval-dir "$EVAL_PATH" ci

if [[ "$RUN_LIVE" == 1 ]]; then
  echo "=== quick-greedy ==="
  if env ASM_SCORECARD_URL="$SCORECARD_URL" bash "$HOST_EVAL/run-quick-greedy.sh" \
    --target "$TARGET" \
    --suite-id "$SUITE_ID" \
    --label "$LABEL" \
    --unique-id "$UNIQUE_ID" \
    --run-id "$RUN_ID" \
    --group quick-greedy \
    --no-suite-events \
    --expected-total "$EXPECTED_TOTAL"; then
    echo "quick-greedy: pass"
  else
    status=$?
    echo "quick-greedy: fail ($status)"
    publish --kind suite_finished --status failed --reason "quick-greedy failed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
    exit "$status"
  fi
fi

if [[ "$RUN_FULL" == 1 ]]; then
  run_step full greedy-2way \
    bash "$HOST_EVAL/run-greedy-2way.sh"
fi

publish --kind suite_finished --status passed --reason "fast suite passed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
echo FAST_SUITE_DONE
