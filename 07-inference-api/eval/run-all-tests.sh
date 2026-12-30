#!/usr/bin/env bash
# Run every official scorecard suite. Cheap CPU suites go first, then the
# GPU edit checks. Each suite publishes its own named rows. The long
# 23-edit two-way compare stays out of this run.
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
failed=0

if [[ -z "${ASM_SCORECARD_TRIGGER_ID:-}" ]]; then
  export ASM_SCORECARD_TRIGGER_ID="all-tests-$(date -u +%Y%m%dT%H%M%SZ)"
  export ASM_SCORECARD_TRIGGER_SUITE_ID="all-tests"
  export ASM_SCORECARD_TRIGGER_STARTED_MS="$(($(date +%s) * 1000))"
fi

run_suite() {
  local script="$1"
  shift
  echo "=== ${script} ==="
  if ! bash "$EVAL_DIR/$script" "$@"; then
    echo "${script}: fail" >&2
    failed=1
  fi
}

run_suite run-eval-checks.sh
run_suite run-crash-safeguards.sh
run_suite run-tool-calling.sh
run_suite run-gpu-check.sh
run_suite run-greedy-23.sh
run_suite run-quick-greedy.sh --target "${ASM_QUICK_TARGET:-http://127.0.0.1:8080}"
run_suite run-fast-suite.sh --target "${ASM_QUICK_TARGET:-http://127.0.0.1:8080}"

if [[ "$failed" == 1 ]]; then
  echo "ALL_TESTS_FAILED" >&2
  exit 1
fi
echo ALL_TESTS_DONE
