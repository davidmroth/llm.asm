"""Catalog names and descriptions for every published scorecard test."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from scorecard.catalog import load_catalog, suite_title, test_description, test_title


FIXTURE_FILES = (
    "quick.json",
    "variants.json",
    "incidents.json",
    "heldout.json",
)
REQUIRED_TEST_IDS = (
    "unit-tests",
    "harness-ci",
    "greedy-2way",
    "exhausted_turn_budget_does_not_force_token_before_prefill",
    "wrap_up_tokens_wait_until_the_session_is_ready_to_write",
    "force_grant_during_prompt_reading_does_not_stop_the_worker",
    "live_exhausted_budget_next_request_stays_up",
    "pi_read_and_bash_calls_keep_declared_arguments",
    "pi_tools_reject_unexpected_mistyped_and_missing_arguments",
    "wrap_up_then_pi_bash_call_keeps_the_quoted_command",
    "unexpected_read_argument_is_corrected_once",
    "wrap_up_then_unexpected_argument_still_corrects_once",
    "failed_unexpected_argument_correction_returns_502",
    "wrap_up_visible_length_stall_is_not_a_finished_tool_turn",
    "test_it_passes_a_declared_read_with_offset_and_limit",
    "test_it_fails_an_unexpected_read_argument",
    "test_it_fails_http_502_unexpected_tool_argument",
    "test_it_fails_wrap_up_length_stall_with_no_tool_call",
    "test_it_fails_an_unmatched_bash_quote",
    "test_it_passes_a_quoted_bash_command",
    "test_dashboard_request_3744_shape_fails",
    "test_dashboard_request_3727_shape_fails",
    "test_transcript_fails_a_rejected_read_and_unmatched_shell",
)


def fixture_task_ids() -> list[str]:
    ids: list[str] = []
    for name in FIXTURE_FILES:
        payload = json.loads((EVAL_DIR / "fixtures" / name).read_text(encoding="utf-8"))
        ids.extend(task["id"] for task in payload["tasks"])
    return ids


class CatalogTests(unittest.TestCase):
    def test_every_fixture_task_has_a_human_name_and_description(self) -> None:
        missing = [
            task_id
            for task_id in fixture_task_ids()
            if test_title(task_id) == task_id or not test_description(task_id)
        ]
        self.assertEqual(missing, [])

    def test_crash_and_cheap_checks_have_human_names_and_descriptions(self) -> None:
        missing = [
            test_id
            for test_id in REQUIRED_TEST_IDS
            if test_title(test_id) == test_id or not test_description(test_id)
        ]
        self.assertEqual(missing, [])

    def test_suite_titles_are_readable(self) -> None:
        self.assertEqual(suite_title("quick-greedy"), "Quick 23 greedy")
        self.assertEqual(suite_title("crash-safeguards"), "Crash safeguards")
        self.assertEqual(suite_title("tool-calling"), "Tool calling")
        self.assertEqual(suite_title("fast-suite"), "Fast suite")
        self.assertEqual(suite_title("eval-checks"), "Eval checks")
        self.assertEqual(suite_title("gpu-check"), "GPU check")
        self.assertEqual(suite_title("greedy-23"), "Greedy 23")

    def test_crash_test_description_names_the_failure(self) -> None:
        description = test_description("exhausted_turn_budget_does_not_force_token_before_prefill")
        self.assertIsNotNone(description)
        self.assertIn("thinking budget", description or "")
        catalog = load_catalog()
        self.assertIn("crash-safeguards", catalog["suites"])
        self.assertTrue(catalog["suites"]["tool-calling"]["launch_from_scorecard"])
        self.assertEqual(catalog["suites"]["tool-calling"]["launch_script"], "run-tool-calling.sh")
        self.assertTrue(catalog["suites"]["crash-safeguards"]["launch_from_scorecard"])
        self.assertTrue(catalog["suites"]["eval-checks"]["launch_from_scorecard"])
        self.assertEqual(catalog["suites"]["eval-checks"]["launch_script"], "run-eval-checks.sh")
        self.assertTrue(catalog["suites"]["all-tests"]["launch_from_scorecard"])
        self.assertEqual(catalog["suites"]["all-tests"]["launch_script"], "run-all-tests.sh")
        self.assertTrue(catalog["suites"]["fast-suite"]["launch_from_scorecard"])
        self.assertTrue(catalog["suites"]["greedy-23"]["launch_from_scorecard"])
        self.assertTrue(catalog["suites"]["gpu-check"]["launch_from_scorecard"])
        self.assertEqual(catalog["suites"]["gpu-check"]["launch_script"], "run-gpu-check.sh")
        self.assertTrue(catalog["suites"]["quick-greedy"]["launch_from_scorecard"])

    def test_every_catalog_test_has_a_known_group(self) -> None:
        catalog = load_catalog()
        known_groups = set(catalog["groups"])
        missing = [
            test_id
            for test_id, entry in catalog["tests"].items()
            if entry.get("group") not in known_groups
        ]
        self.assertEqual(missing, [])
        self.assertEqual(len(catalog["tests"]), 285)


if __name__ == "__main__":
    unittest.main()
