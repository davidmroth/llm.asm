#!/usr/bin/env bash
# Run the tool-calling tests and publish each one to the scorecard.
# The official suite is /dashboard/scorecard. Every check must appear there
# as its own named row. Live generation is opt-in and must not target a
# live chat on port 8080.
set -euo pipefail

# shellcheck source=scorecard-env.sh
source "$(cd "$(dirname "$0")" && pwd)/scorecard-env.sh"
LABEL="${ASM_SCORECARD_LABEL:-tool-calling}"
SHORT_HEX="$(od -An -tx1 -N3 /dev/urandom | tr -d ' \n')"
UNIQUE_ID="${ASM_SCORECARD_UNIQUE_ID:-$(date -u +%Y%m%dT%H%M%SZ)-${SHORT_HEX}}"
SUITE_ID="tool-calling"
RUN_ID="${ASM_SCORECARD_RUN_ID:-${SUITE_ID}-${UNIQUE_ID}}"
RUN_LIVE=0
ENDPOINT="${ASM_TOOL_CALLING_ENDPOINT:-http://127.0.0.1:18080}"
MODEL="${ASM_EVAL_MODEL:-qwen3.8-flash-next}"

PYTHON_TESTS=(
  test_it_passes_a_declared_read_with_offset_and_limit
  test_it_fails_an_unexpected_read_argument
  test_it_fails_http_502_unexpected_tool_argument
  test_it_fails_wrap_up_length_stall_with_no_tool_call
  test_it_fails_an_unmatched_bash_quote
  test_it_passes_a_quoted_bash_command
  test_dashboard_request_3744_shape_fails
  test_dashboard_request_3727_shape_fails
  test_transcript_fails_a_rejected_read_and_unmatched_shell
)

RUST_TESTS=(
  pi_read_and_bash_calls_keep_declared_arguments
  pi_tools_reject_unexpected_mistyped_and_missing_arguments
  wrap_up_then_pi_bash_call_keeps_the_quoted_command
  unexpected_read_argument_is_corrected_once
  wrap_up_then_unexpected_argument_still_corrects_once
  failed_unexpected_argument_correction_returns_502
  wrap_up_visible_length_stall_is_not_a_finished_tool_turn
)

usage() {
  echo "usage: $0 [--live] [--endpoint URL] [--transcript PATH] [--dashboard PATH --conversation ID]" >&2
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "${1:-}" == "--transcript" ]]; then
  python3 "$SCRIPT_EVAL/tool_calling.py" score-transcript "$2"
  exit $?
fi

if [[ "${1:-}" == "--dashboard" ]]; then
  conversation="${4:-}"
  if [[ "${3:-}" == "--conversation" ]]; then
    python3 "$SCRIPT_EVAL/tool_calling.py" score-dashboard "$2" --conversation "$conversation"
  else
    python3 "$SCRIPT_EVAL/tool_calling.py" score-dashboard "$2"
  fi
  exit $?
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --live)
      RUN_LIVE=1
      shift
      ;;
    --endpoint)
      ENDPOINT="$2"
      shift 2
      ;;
    *)
      usage
      exit 64
      ;;
  esac
done

EXPECTED_TOTAL=$(( ${#PYTHON_TESTS[@]} + ${#RUST_TESTS[@]} ))
if [[ "$RUN_LIVE" == 1 ]]; then
  EXPECTED_TOTAL=$((EXPECTED_TOTAL + 1))
fi

publish() {
  run_eval_python "$EVAL_PATH/scorecard_publish.py" \
    --suite-id "$SUITE_ID" --label "$LABEL" --unique-id "$UNIQUE_ID" --run-id "$RUN_ID" "$@"
}

publish_result() {
  local test_id="$1"
  local started="$2"
  local status="$3"
  local reason="$4"
  local elapsed=$(( $(date +%s%3N) - started ))
  publish --kind test_finished --group tool-calling --test-id "$test_id" --status "$status" --reason "$reason" --elapsed-ms "$elapsed"
}

SUITE_STARTED_MS="$(date +%s%3N)"
publish --kind suite_started --name "Tool calling" --expected-total "$EXPECTED_TOTAL"

failed=0
for test_id in "${PYTHON_TESTS[@]}"; do
  echo "=== $test_id ==="
  publish --kind test_started --group tool-calling --test-id "$test_id" --status running
  started="$(date +%s%3N)"
  if run_eval_unittest "tests.test_tool_calling.ToolCallingScoreTests.${test_id}"; then
    echo "$test_id: pass"
    publish_result "$test_id" "$started" passed passed
  else
    status=$?
    echo "$test_id: fail ($status)"
    publish_result "$test_id" "$started" failed "exit $status"
    failed=1
  fi
done

echo "=== compile rust tool-calling tests ==="
if ! compile_cargo_tests; then
  echo "rust tool-calling compile failed"
  for test_id in "${RUST_TESTS[@]}"; do
    publish --kind test_started --group tool-calling --test-id "$test_id" --status running
    publish --kind test_finished --group tool-calling --test-id "$test_id" --status failed --reason "compile failed" --elapsed-ms 0
  done
  publish --kind suite_finished --status failed --reason "tool calling compile failed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
  exit 1
fi

for test_id in "${RUST_TESTS[@]}"; do
  echo "=== $test_id ==="
  publish --kind test_started --group tool-calling --test-id "$test_id" --status running
  started="$(date +%s%3N)"
  if run_cargo_test "tool_calling_tests::${test_id}"; then
    echo "$test_id: pass"
    publish_result "$test_id" "$started" passed passed
  else
    status=$?
    echo "$test_id: fail ($status)"
    publish_result "$test_id" "$started" failed "exit $status"
    failed=1
  fi
done

if [[ "$failed" == 0 ]]; then
  publish --kind suite_finished --status passed --reason "tool calling passed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
  echo TOOL_CALLING_DONE
  exit 0
fi
publish --kind suite_finished --status failed --reason "tool calling failed" --elapsed-ms $(( $(date +%s%3N) - SUITE_STARTED_MS ))
exit 1
