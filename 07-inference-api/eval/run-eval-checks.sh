#!/usr/bin/env bash
# Run every CPU eval and harness check and publish each one to the scorecard.
# The official suite is /dashboard/scorecard. Every check must appear there
# as its own named row. This suite leaves port 8080 up.
set -euo pipefail

# shellcheck source=scorecard-env.sh
source "$(cd "$(dirname "$0")" && pwd)/scorecard-env.sh"
LABEL="${ASM_SCORECARD_LABEL:-eval-checks}"
SHORT_HEX="$(od -An -tx1 -N3 /dev/urandom | tr -d ' \n')"
UNIQUE_ID="${ASM_SCORECARD_UNIQUE_ID:-$(date -u +%Y%m%dT%H%M%SZ)-${SHORT_HEX}}"
SUITE_ID="eval-checks"
RUN_ID="${ASM_SCORECARD_RUN_ID:-${SUITE_ID}-${UNIQUE_ID}}"

publish() {
  run_eval_python "$EVAL_PATH/scorecard_publish.py" \
    --suite-id "$SUITE_ID" --label "$LABEL" --unique-id "$UNIQUE_ID" --run-id "$RUN_ID" "$@"
}

count_checks() {
  local script="$1"
  run_eval_python "$EVAL_PATH/$script" --eval-dir "$EVAL_PATH" --list | wc -l | tr -d ' '
}

PYTHON_COUNT="$(count_checks eval_checks.py)"
HARNESS_COUNT="$(count_checks harness_checks.py)"
EXPECTED_TOTAL=$((PYTHON_COUNT + HARNESS_COUNT))

SUITE_STARTED_MS="$(date +%s%3N)"
publish --kind suite_started --name "Eval checks" --expected-total "$EXPECTED_TOTAL"

failed=0
if ! run_eval_python "$EVAL_PATH/eval_checks.py" \
  --eval-dir "$EVAL_PATH" \
  --suite-id "$SUITE_ID" \
  --label "$LABEL" \
  --unique-id "$UNIQUE_ID" \
  --run-id "$RUN_ID" \
  --no-suite-events; then
  failed=1
fi

if ! run_eval_python "$EVAL_PATH/harness_checks.py" \
  --eval-dir "$EVAL_PATH" \
  --suite-id "$SUITE_ID" \
  --label "$LABEL" \
  --unique-id "$UNIQUE_ID" \
  --run-id "$RUN_ID"; then
  failed=1
fi

if [[ "$failed" == 0 ]]; then
  publish --kind suite_finished --status passed --reason "eval checks passed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
  echo EVAL_CHECKS_DONE
  exit 0
fi
publish --kind suite_finished --status failed --reason "eval checks failed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
exit 1
