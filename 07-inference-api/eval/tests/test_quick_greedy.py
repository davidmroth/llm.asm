"""One behavior per test for the fast 23-task greedy check."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from harness.models import OracleResult, TrialRecord
from harness.scorer import score_trial
from quick_greedy import (
    apply_reference_edit,
    build_chat_payload,
    load_quick_manifest,
    load_quick_tasks,
    quick_gate_failures,
    run_quick_trial,
    run_quick_score,
    should_stop_after,
)
from harness.models import Regime
from scorecard import MemorySink


def _trial(task_id: str, *, exact: bool) -> TrialRecord:
    tasks = {task.id: task for task in load_quick_tasks(EVAL_DIR)}
    task = tasks[task_id]
    oracle = None
    if exact:
        oracle = OracleResult(True, "edit", False, None, task.expected_content, "ok")
    return score_trial(
        run_id="quick-test",
        task=task,
        regime="greedy",
        seed=0,
        is_mock=False,
        request_ids=[],
        attempts=1,
        first_attempt_exact=exact,
        oracle_result=oracle,
        latency_ms=10.0,
    )


class QuickFixtureTests(unittest.TestCase):
    def test_it_loads_twenty_three_hashed_quick_tasks(self) -> None:
        tasks = load_quick_tasks(EVAL_DIR, verify_hashes=True)
        self.assertEqual(len(tasks), 23)
        self.assertEqual(len({task.id for task in tasks}), 23)

    def test_reference_edits_produce_the_expected_bytes(self) -> None:
        for task in load_quick_tasks(EVAL_DIR):
            self.assertEqual(apply_reference_edit(task.input_content, task.reference_edit), task.expected_content)

    def test_easy_tasks_are_ordered_before_the_harder_families(self) -> None:
        ids = [task.id for task in load_quick_tasks(EVAL_DIR)]
        self.assertEqual(ids[0], "quick-indent-0")
        self.assertLess(ids.index("quick-indent-0"), ids.index("quick-unicode"))
        self.assertEqual(ids[-1], "quick-journey")

    def test_thinking_stays_off_in_the_quick_budget(self) -> None:
        manifest = load_quick_manifest(EVAL_DIR)
        self.assertFalse(manifest["budgets"]["enable_thinking"])
        self.assertEqual(manifest["budgets"]["max_output_tokens"], 128)
        self.assertEqual(manifest["budgets"]["per_trial_timeout_s"], 20)
        self.assertEqual(manifest["budgets"]["max_tool_rounds"], 4)

    def test_mixed_prompt_names_the_tab_and_two_space_assignment(self) -> None:
        tasks = {task.id: task for task in load_quick_tasks(EVAL_DIR)}
        mixed = tasks["quick-mixed"]
        self.assertIn("tab followed by two spaces", mixed.prompt)
        self.assertIn("Leave let flag = false; unchanged", mixed.prompt)
        self.assertEqual(mixed.reference_edit["edits"][0]["oldText"], "\t  flag = false;")
        self.assertIn("\tlet flag = false;", mixed.expected_content)
        self.assertIn("\t  flag = true;", mixed.expected_content)

    def test_baseline_requires_every_quick_task_including_mixed(self) -> None:
        tasks = load_quick_tasks(EVAL_DIR)
        baseline = json.loads((EVAL_DIR / "fixtures" / "quick_baseline.json").read_text(encoding="utf-8"))
        self.assertEqual(baseline["known_misses"], [])
        self.assertEqual(baseline["exact_pass_count"], 23)
        self.assertEqual(set(baseline["required_exact"]), {task.id for task in tasks})
        self.assertIn("quick-mixed", baseline["required_exact"])


class QuickPayloadTests(unittest.TestCase):
    def test_chat_payload_disables_thinking(self) -> None:
        task = load_quick_tasks(EVAL_DIR)[0]
        payload = build_chat_payload(
            task=task,
            regime=Regime(name="greedy", temperature=0.0, top_k=1, top_p=1.0, seeds=[0]),
            model_id="qwen3.8-flash-next",
            conversation_id="asm-eval-quick",
            messages=[],
            max_tokens=128,
            enable_thinking=False,
        )
        self.assertIs(payload["enable_thinking"], False)
        self.assertEqual(payload["max_tokens"], 128)
        self.assertEqual(payload["temperature"], 0.0)


class QuickGateTests(unittest.TestCase):
    def test_fail_fast_stops_on_a_required_miss(self) -> None:
        trial = _trial("quick-indent-0", exact=False)
        self.assertTrue(should_stop_after(trial, fail_fast=True, required_exact=["quick-indent-0"]))

    def test_fail_fast_continues_after_a_known_miss(self) -> None:
        trial = _trial("quick-unicode", exact=False)
        self.assertFalse(should_stop_after(trial, fail_fast=True, required_exact=["quick-indent-0"]))

    def test_gate_rejects_a_lost_required_exact_pass(self) -> None:
        trials = [_trial("quick-indent-0", exact=False)]
        failures = quick_gate_failures(
            trials,
            expected_trials=23,
            required_exact=["quick-indent-0"],
            stopped_early=True,
        )
        self.assertEqual(
            failures,
            ["completed 1 trials, expected 23", "lost exact pass: quick-indent-0"],
        )

    def test_gate_accepts_a_complete_baseline_match(self) -> None:
        tasks = load_quick_tasks(EVAL_DIR)
        trials = [_trial(task.id, exact=True) for task in tasks]
        failures = quick_gate_failures(
            trials,
            expected_trials=23,
            required_exact=[task.id for task in tasks],
            stopped_early=False,
        )
        self.assertEqual(failures, [])


class QuickTrialTests(unittest.TestCase):
    def test_a_read_then_edit_can_still_pass(self) -> None:
        task = load_quick_tasks(EVAL_DIR)[0]
        rounds = {"count": 0}

        def chat(_endpoint: str, _payload: dict, _timeout: int) -> tuple[dict, str | None]:
            rounds["count"] += 1
            if rounds["count"] == 1:
                arguments = {"path": task.path}
                name = "read"
            else:
                arguments = {"path": task.path, "edits": [{"oldText": "return 1;", "newText": "return 2;"}]}
                name = "edit"
            return (
                {
                    "choices": [{"message": {"tool_calls": [{"id": f"call_{rounds['count']}", "function": {"name": name, "arguments": json.dumps(arguments)}}]}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                },
                f"req-{rounds['count']}",
            )

        def oracle(request: dict, **_kwargs) -> OracleResult:
            names = [call["name"] for call in request["calls"]]
            content = request["initial_content"]
            if names[-1] == "read":
                return OracleResult(True, "read", False, None, content, content)
            raw = request["calls"][-1]["raw_arguments"]
            parsed = json.loads(raw)
            for edit in parsed["edits"]:
                content = content.replace(edit["oldText"], edit["newText"], 1)
            return OracleResult(True, "edit", False, None, content, "ok")

        trial = run_quick_trial(
            run_id="quick-test",
            eval_dir=EVAL_DIR,
            task=task,
            regime=Regime(name="greedy", temperature=0.0, top_k=1, top_p=1.0, seeds=[0]),
            target_url="http://127.0.0.1:18080",
            model_id="qwen3.8-flash-next",
            conversation_id="asm-eval-quick",
            max_tokens=128,
            timeout_s=20,
            max_tool_rounds=4,
            enable_thinking=False,
            chat_fn=chat,
            oracle_fn=oracle,
        )
        self.assertTrue(trial.exact_pass)
        self.assertEqual(trial.attempts, 2)
        self.assertFalse(trial.first_attempt_exact)


class QuickScoreTests(unittest.TestCase):
    def test_score_stops_after_the_first_required_miss(self) -> None:
        tasks = load_quick_tasks(EVAL_DIR)

        def chat(_endpoint: str, payload: dict, _timeout: int) -> tuple[dict, str | None]:
            path = payload["messages"][1]["content"]
            if "src/quick/s0.ts" in path:
                arguments = {"path": "src/quick/s0.ts", "edits": [{"oldText": "return 1;", "newText": "return 9;"}]}
            else:
                arguments = {"path": "src/quick/s3.ts", "edits": [{"oldText": "   return 1;", "newText": "   return 2;"}]}
            return (
                {
                    "choices": [{"message": {"tool_calls": [{"id": "call_1", "function": {"name": "edit", "arguments": json.dumps(arguments)}}]}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                },
                "req-1",
            )

        def oracle(request: dict, **_kwargs) -> OracleResult:
            content = request["initial_content"]
            raw = request["calls"][0]["raw_arguments"]
            parsed = json.loads(raw)
            for edit in parsed["edits"]:
                content = content.replace(edit["oldText"], edit["newText"], 1)
            return OracleResult(True, "edit", False, None, content, "ok")

        with tempfile.TemporaryDirectory() as tmp:
            eval_copy = Path(tmp) / "eval"
            (eval_copy / "fixtures").mkdir(parents=True)
            for name in ("quick_manifest.json",):
                (eval_copy / name).write_text((EVAL_DIR / name).read_text(encoding="utf-8"), encoding="utf-8")
            for name in ("quick.json", "quick_hashes.json"):
                (eval_copy / "fixtures" / name).write_text(
                    (EVAL_DIR / "fixtures" / name).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            (eval_copy / "fixtures" / "quick_baseline.json").write_text(
                json.dumps({"required_exact": ["quick-indent-0"], "known_misses": []}),
                encoding="utf-8",
            )
            result = run_quick_score(
                eval_dir=eval_copy,
                out_root=Path(tmp) / "runs",
                target_url="http://127.0.0.1:18080",
                fail_fast=True,
                chat_fn=chat,
                oracle_fn=oracle,
                sink=MemorySink(),
            )
        self.assertEqual(result["outcome"], "failed")
        self.assertEqual(result["details"]["completed_trials"], 1)
        self.assertTrue(result["details"]["stopped_early"])
        self.assertEqual(tasks[0].id, "quick-indent-0")

    def test_score_joins_outer_suite_without_emitting_suite_boundaries(self) -> None:
        def chat(_endpoint: str, _payload: dict, _timeout: int) -> tuple[dict, str | None]:
            arguments = {"path": "src/quick/s0.ts", "edits": [{"oldText": "return 1;", "newText": "return 9;"}]}
            return (
                {
                    "choices": [{"message": {"tool_calls": [{"id": "call_1", "function": {"name": "edit", "arguments": json.dumps(arguments)}}]}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                },
                "req-1",
            )

        def oracle(request: dict, **_kwargs) -> OracleResult:
            content = request["initial_content"]
            parsed = json.loads(request["calls"][0]["raw_arguments"])
            for edit in parsed["edits"]:
                content = content.replace(edit["oldText"], edit["newText"], 1)
            return OracleResult(True, "edit", False, None, content, "ok")

        sink = MemorySink()
        with tempfile.TemporaryDirectory() as tmp:
            eval_copy = Path(tmp) / "eval"
            (eval_copy / "fixtures").mkdir(parents=True)
            (eval_copy / "quick_manifest.json").write_text((EVAL_DIR / "quick_manifest.json").read_text(encoding="utf-8"), encoding="utf-8")
            for name in ("quick.json", "quick_hashes.json"):
                (eval_copy / "fixtures" / name).write_text((EVAL_DIR / "fixtures" / name).read_text(encoding="utf-8"), encoding="utf-8")
            (eval_copy / "fixtures" / "quick_baseline.json").write_text(
                json.dumps({"required_exact": ["quick-indent-0"], "known_misses": []}),
                encoding="utf-8",
            )
            run_quick_score(
                eval_dir=eval_copy,
                out_root=Path(tmp) / "runs",
                target_url="http://127.0.0.1:18080",
                fail_fast=True,
                chat_fn=chat,
                oracle_fn=oracle,
                sink=sink,
                scorecard_suite_id="fast-suite",
                scorecard_run_id="fast-joined-1",
                scorecard_group="quick-greedy",
                emit_suite_events=False,
            )
        kinds = [event.kind for event in sink.events]
        self.assertNotIn("suite_started", kinds)
        self.assertNotIn("suite_finished", kinds)
        finished = sink.events[-1]
        self.assertEqual(finished.run_id, "fast-joined-1")
        self.assertEqual(finished.suite_id, "fast-suite")
        self.assertEqual(finished.group, "quick-greedy")
        self.assertIn("diff", finished.details)
        self.assertEqual(finished.details["attempts"], 4)


if __name__ == "__main__":
    unittest.main()
