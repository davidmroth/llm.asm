#!/usr/bin/env bash
# Fail-fast quality loop. Cheap checks run first. The long 23-edit
# two-way compare stays last and runs only with --full.
# Every cheap check is published as its own named scorecard row.
set -euo pipefail

# shellcheck source=scorecard-env.sh
source "$(cd "$(dirname "$0")" && pwd)/scorecard-env.sh"
HOST_EVAL="$SCRIPT_EVAL"
TARGET="${ASM_QUICK_TARGET:-http://ai.home.arpa:8080}"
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

count_checks() {
  local script="$1"
  run_eval_python "$EVAL_PATH/$script" --eval-dir "$EVAL_PATH" --list | wc -l | tr -d ' '
}

PYTHON_COUNT="$(count_checks eval_checks.py)"
HARNESS_COUNT="$(count_checks harness_checks.py)"
EXPECTED_TOTAL=$((PYTHON_COUNT + HARNESS_COUNT))
if [[ "$RUN_LIVE" == 1 ]]; then
  EXPECTED_TOTAL=$((EXPECTED_TOTAL + 23))
fi
if [[ "$RUN_FULL" == 1 ]]; then
  EXPECTED_TOTAL=$((EXPECTED_TOTAL + 1))
fi

SUITE_STARTED_MS="$(date +%s%3N)"
publish() {
  run_eval_python "$EVAL_PATH/scorecard_publish.py" \
    --suite-id "$SUITE_ID" --label "$LABEL" --unique-id "$UNIQUE_ID" --run-id "$RUN_ID" "$@"
}

publish --kind suite_started --name "Fast suite" --expected-total "$EXPECTED_TOTAL"

failed=0
echo "=== eval checks ==="
if ! run_eval_python "$EVAL_PATH/eval_checks.py" \
  --eval-dir "$EVAL_PATH" \
  --suite-id "$SUITE_ID" \
  --label "$LABEL" \
  --unique-id "$UNIQUE_ID" \
  --run-id "$RUN_ID" \
  --no-suite-events; then
  failed=1
fi

echo "=== harness checks ==="
if ! run_eval_python "$EVAL_PATH/harness_checks.py" \
  --eval-dir "$EVAL_PATH" \
  --suite-id "$SUITE_ID" \
  --label "$LABEL" \
  --unique-id "$UNIQUE_ID" \
  --run-id "$RUN_ID"; then
  failed=1
fi

if [[ "$failed" == 1 ]]; then
  publish --kind suite_finished --status failed --reason "cheap checks failed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
  exit 1
fi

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
  echo "=== greedy-2way ==="
  publish --kind test_started --group full --test-id greedy-2way --status running
  started="$(date +%s%3N)"
  if bash "$HOST_EVAL/run-greedy-2way.sh"; then
    elapsed=$(( $(date +%s%3N) - started ))
    echo "greedy-2way: pass"
    publish --kind test_finished --group full --test-id greedy-2way --status passed --reason passed --elapsed-ms "$elapsed"
  else
    status=$?
    elapsed=$(( $(date +%s%3N) - started ))
    echo "greedy-2way: fail ($status)"
    publish --kind test_finished --group full --test-id greedy-2way --status failed --reason "exit $status" --elapsed-ms "$elapsed"
    publish --kind suite_finished --status failed --reason "greedy-2way failed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
    exit "$status"
  fi
fi

publish --kind suite_finished --status passed --reason "fast suite passed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
echo FAST_SUITE_DONE
