#!/usr/bin/env bash
# Run the crash-safeguard tests and publish them to the scorecard.
set -euo pipefail

# shellcheck source=scorecard-env.sh
source "$(cd "$(dirname "$0")" && pwd)/scorecard-env.sh"
LABEL="${ASM_SCORECARD_LABEL:-crash-safeguards}"
SHORT_HEX="$(od -An -tx1 -N3 /dev/urandom | tr -d ' \n')"
UNIQUE_ID="${ASM_SCORECARD_UNIQUE_ID:-$(date -u +%Y%m%dT%H%M%SZ)-${SHORT_HEX}}"
SUITE_ID="crash-safeguards"
RUN_ID="${ASM_SCORECARD_RUN_ID:-${SUITE_ID}-${UNIQUE_ID}}"
TESTS=(
  exhausted_turn_budget_does_not_force_token_before_prefill
  wrap_up_tokens_wait_until_the_session_is_ready_to_write
  force_grant_during_prompt_reading_does_not_stop_the_worker
)

publish() {
  run_eval_python "$EVAL_PATH/scorecard_publish.py" \
    --suite-id "$SUITE_ID" --label "$LABEL" --unique-id "$UNIQUE_ID" --run-id "$RUN_ID" "$@"
}

run_one_test() {
  local test_id="$1"
  run_cargo_test "tests::${test_id}"
}

SUITE_STARTED_MS="$(date +%s%3N)"
publish --kind suite_started --name "Crash safeguards" --expected-total "${#TESTS[@]}"

failed=0
compile_cargo_tests
for test_id in "${TESTS[@]}"; do
  echo "=== $test_id ==="
  publish --kind test_started --group crash-safeguards --test-id "$test_id" --status running
  started="$(date +%s%3N)"
  if run_one_test "$test_id"; then
    elapsed=$(( $(date +%s%3N) - started ))
    echo "$test_id: pass"
    publish --kind test_finished --group crash-safeguards --test-id "$test_id" --status passed --reason passed --elapsed-ms "$elapsed"
  else
    status=$?
    elapsed=$(( $(date +%s%3N) - started ))
    echo "$test_id: fail ($status)"
    publish --kind test_finished --group crash-safeguards --test-id "$test_id" --status failed --reason "exit $status" --elapsed-ms "$elapsed"
    failed=1
  fi
done

if [[ "$failed" == 0 ]]; then
  publish --kind suite_finished --status passed --reason "crash safeguards passed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
  echo CRASH_SAFEGUARDS_DONE
  exit 0
fi
publish --kind suite_finished --status failed --reason "crash safeguards failed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
exit 1
