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
        self.assertEqual(suite_title("fast-suite"), "Fast suite")

    def test_crash_test_description_names_the_failure(self) -> None:
        description = test_description("exhausted_turn_budget_does_not_force_token_before_prefill")
        self.assertIsNotNone(description)
        self.assertIn("thinking budget", description or "")
        catalog = load_catalog()
        self.assertIn("crash-safeguards", catalog["suites"])


if __name__ == "__main__":
    unittest.main()
