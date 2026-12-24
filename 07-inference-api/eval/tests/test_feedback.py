"""One behavior per test for retry feedback and saved tool calls."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from harness.calls import recorded_call
from harness.feedback import round_feedback
from harness.models import FailureClass, OracleResult, TrialRecord
from harness.scorer import score_trial
from harness.storage import RunStore


def _sample_task():
    from harness.models import Task

    return Task(
        id="t-1",
        cohort="incidents",
        path="src/sim/BattleSim.ts",
        language="typescript",
        prompt="update",
        input_content="  const x = 1;\n",
        expected_content="  const x = 2;\n",
        expected_sha256="unused",
        reference_edit={"path": "src/sim/BattleSim.ts", "edits": [{"oldText": "  const x = 1;", "newText": "  const x = 2;"}]},
        functional_checks=[{"type": "contains", "value": "const x = 2;"}],
    )


class FeedbackTests(unittest.TestCase):
    def test_read_feedback_returns_file_text(self) -> None:
        oracle = OracleResult(True, "read", False, None, "  const x = 1;\n", "  const x = 1;\n")
        self.assertEqual(
            round_feedback(oracle, task_path="src/sim/BattleSim.ts", initial_content="  const x = 1;\n"),
            "  const x = 1;\n",
        )

    def test_failed_edit_returns_oracle_error(self) -> None:
        oracle = OracleResult(
            False,
            "edit",
            True,
            "ENOENT: no such file or directory, access '/sim/BattleSim.ts'",
            "  const x = 1;\n",
            None,
        )
        self.assertEqual(
            round_feedback(oracle, task_path="src/sim/BattleSim.ts", initial_content="  const x = 1;\n"),
            "ENOENT: no such file or directory, access '/sim/BattleSim.ts'",
        )

    def test_unchanged_file_names_exact_path(self) -> None:
        oracle = OracleResult(True, "edit", False, None, "  const x = 1;\n", "ok")
        self.assertEqual(
            round_feedback(oracle, task_path="src/sim/BattleSim.ts", initial_content="  const x = 1;\n"),
            "the file is unchanged at src/sim/BattleSim.ts; edited file did not match expected bytes",
        )


class ToolCallRecordTests(unittest.TestCase):
    def test_recorded_call_keeps_name_path_and_arguments(self) -> None:
        recorded = recorded_call(
            {
                "function": {
                    "name": "read",
                    "arguments": json.dumps({"path": "src/sim/journey.ts", "offset": 4, "limit": 5}),
                }
            }
        )
        self.assertEqual(recorded["name"], "read")
        self.assertEqual(recorded["path"], "src/sim/journey.ts")
        self.assertEqual(recorded["arguments"]["offset"], 4)

    def test_trial_record_keeps_tool_calls(self) -> None:
        task = _sample_task()
        calls = [{"name": "read", "path": task.path, "arguments": {"path": task.path}}]
        trial = score_trial(
            run_id="r",
            task=task,
            regime="greedy",
            seed=0,
            is_mock=False,
            request_ids=["1"],
            attempts=1,
            first_attempt_exact=False,
            oracle_result=OracleResult(True, "read", False, None, task.input_content, task.input_content),
            latency_ms=1.0,
            tool_calls=calls,
        )
        self.assertEqual(trial.tool_calls, calls)
        restored = TrialRecord.from_dict(trial.to_dict())
        self.assertEqual(restored.tool_calls, calls)

    def test_old_trial_record_without_tool_calls_still_loads(self) -> None:
        raw = {
            "run_id": "old",
            "trial_id": "t-1:greedy:seed0",
            "task_id": "t-1",
            "cohort": "incidents",
            "regime": "greedy",
            "seed": 0,
            "is_mock": False,
            "request_ids": ["1"],
            "attempts": 1,
            "first_attempt_exact": False,
            "recovered_exact": False,
            "exact_pass": False,
            "functional_pass": False,
            "failure_class": FailureClass.EXACT_COPY_MISMATCH.value,
            "first_diff": None,
            "error_message": "edited file did not match expected bytes",
            "latency_ms": 1.0,
            "prompt_tokens": 1,
            "cached_tokens": 0,
            "completion_tokens": 1,
        }
        restored = TrialRecord.from_dict(raw)
        self.assertEqual(restored.tool_calls, [])

    def test_store_round_trip_keeps_tool_calls(self) -> None:
        task = _sample_task()
        calls = [{"name": "edit", "path": task.path, "arguments": {"path": task.path}}]
        trial = score_trial(
            run_id="store",
            task=task,
            regime="greedy",
            seed=0,
            is_mock=True,
            request_ids=["9"],
            attempts=2,
            first_attempt_exact=False,
            oracle_result=OracleResult(True, "edit", False, None, task.expected_content, "ok"),
            latency_ms=2.0,
            tool_calls=calls,
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp), run_id="store")
            store.append_trial(trial)
            loaded = store.load_trials()
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].tool_calls, calls)


if __name__ == "__main__":
    unittest.main()
