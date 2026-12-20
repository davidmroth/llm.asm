"""Unit tests for the ASM Flash Next evaluation harness (one behavior per test)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from harness.config import EvalConfigError, load_manifest, load_mutations, load_tasks
from harness.models import FailureClass, OracleResult, Outcome, Task
from harness.reference import compare_reference_outputs
from harness.safety import check_endpoint_safe, check_workspace_safe, parse_nvidia_smi_free_mib
from harness.scorer import (
    aggregate_scorecard,
    compare_scorecards,
    first_diff_line,
    quality_gate_failures,
    render_markdown,
    score_trial,
)
from harness.stateful import evaluate_stateful_observations
from harness.storage import RunStore, generate_run_id
from harness.worker_parity import (
    decode_frame_stream,
    encode_frame_stream,
    encode_limit_word,
    find_first_byte_divergence,
    find_first_token_divergence,
    run_mock_worker_protocol_checks,
)


def _sample_task(task_id: str = "t-1", cohort: str = "incidents") -> Task:
    return Task(
        id=task_id,
        cohort=cohort,
        path="src/sim/BattleSim.ts",
        language="typescript",
        prompt="update",
        input_content="  const x = 1;\n",
        expected_content="  const x = 2;\n",
        expected_sha256="unused",
        reference_edit={"path": "src/sim/BattleSim.ts", "edits": [{"oldText": "  const x = 1;", "newText": "  const x = 2;"}]},
        functional_checks=[{"type": "contains", "value": "const x = 2;"}],
    )


class ConfigTests(unittest.TestCase):
    def test_loads_frozen_manifest_and_verified_hashes(self) -> None:
        manifest = load_manifest(EVAL_DIR)
        tasks = load_tasks(manifest, EVAL_DIR, verify_hashes=True)
        self.assertEqual(len(tasks), 23)
        self.assertEqual(len(load_mutations(manifest, EVAL_DIR)), 10)

    def test_rejects_tampered_expected_hash(self) -> None:
        manifest = load_manifest(EVAL_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fixtures").mkdir()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for name in ("incidents", "variants", "heldout", "mutations"):
                (root / "fixtures" / f"{name}.json").write_text(
                    (EVAL_DIR / "fixtures" / f"{name}.json").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            hashes = json.loads((EVAL_DIR / "fixtures" / "expected_hashes.json").read_text(encoding="utf-8"))
            hashes["inc-01-indent-6to7"] = "0" * 64
            (root / "fixtures" / "expected_hashes.json").write_text(json.dumps(hashes), encoding="utf-8")
            with self.assertRaises(EvalConfigError):
                load_tasks(manifest, root, verify_hashes=True)


class SafetyTests(unittest.TestCase):
    def test_blocks_production_ui_host(self) -> None:
        manifest = load_manifest(EVAL_DIR)
        res = check_endpoint_safe("https://mobilecode.efficientitpros.com", "asm-eval-1", manifest["safety"])
        self.assertFalse(res.allowed)
        self.assertEqual(res.outcome, Outcome.BLOCKED)

    def test_blocks_production_inference_port_without_override(self) -> None:
        manifest = load_manifest(EVAL_DIR)
        res = check_endpoint_safe("http://ai.home.arpa:8080", "asm-eval-1", manifest["safety"])
        self.assertFalse(res.allowed)
        self.assertEqual(res.outcome, Outcome.BLOCKED)

    def test_requires_isolated_conversation_prefix(self) -> None:
        manifest = load_manifest(EVAL_DIR)
        res = check_endpoint_safe("http://127.0.0.1:18080", "live-chat-1", manifest["safety"])
        self.assertFalse(res.allowed)

    def test_allows_isolated_loopback_with_eval_prefix(self) -> None:
        manifest = load_manifest(EVAL_DIR)
        res = check_endpoint_safe("http://127.0.0.1:18080", "asm-eval-run1", manifest["safety"])
        self.assertTrue(res.allowed)

    def test_blocks_live_workspace_path(self) -> None:
        res = check_workspace_safe(Path("/data/projects/TotalWar Clone"))
        self.assertFalse(res.allowed)

    def test_parses_nvidia_smi_free_mib(self) -> None:
        devices = parse_nvidia_smi_free_mib("0, 22930, 24576\n1, 22382, 24576\n")
        self.assertEqual(devices[0]["free_mib"], 1646)
        self.assertEqual(devices[1]["free_mib"], 2194)


class StorageTests(unittest.TestCase):
    def test_unique_run_ids_and_restart_safe_resume(self) -> None:
        self.assertNotEqual(generate_run_id(), generate_run_id())
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp), run_id="run-fixed")
            task = _sample_task()
            trial = score_trial(
                run_id="run-fixed",
                task=task,
                regime="greedy",
                seed=0,
                is_mock=True,
                request_ids=["r1"],
                attempts=1,
                first_attempt_exact=True,
                oracle_result=OracleResult(True, "edit", False, None, task.expected_content, "ok"),
                latency_ms=12.5,
            )
            store.append_trial(trial)
            # Simulate truncated tail line from abrupt kill
            with open(store.trials_path, "a", encoding="utf-8") as fh:
                fh.write('{"run_id":"trunc')
            reloaded = RunStore(Path(tmp), run_id="run-fixed")
            self.assertEqual(len(reloaded.load_trials()), 1)
            self.assertEqual(reloaded.completed_keys(), {("t-1", "greedy", 0)})


class ScorerTests(unittest.TestCase):
    def test_classifies_whitespace_indent_mismatch(self) -> None:
        task = _sample_task()
        res = OracleResult(False, "edit", True, "Could not find the exact text in src/sim/BattleSim.ts", task.input_content, None)
        trial = score_trial(
            run_id="r", task=task, regime="greedy", seed=0, is_mock=False, request_ids=["1"],
            attempts=1, first_attempt_exact=False, oracle_result=res, latency_ms=10.0,
        )
        self.assertFalse(trial.exact_pass)
        self.assertEqual(trial.failure_class, FailureClass.WHITESPACE_INDENT_MISMATCH)

    def test_classifies_line_ending_mismatch_without_normalizing(self) -> None:
        task = Task(
            id="crlf", cohort="variants", path="a.ts", language="typescript", prompt="p",
            input_content="a\r\n", expected_content="b\r\n", expected_sha256="x",
            reference_edit={}, functional_checks=[],
        )
        trial = score_trial(
            run_id="r", task=task, regime="greedy", seed=0, is_mock=False, request_ids=["1"],
            attempts=1, first_attempt_exact=False,
            oracle_result=OracleResult(True, "write", False, None, "b\n", "ok"),
            latency_ms=1.0,
        )
        self.assertFalse(trial.exact_pass)
        self.assertEqual(trial.failure_class, FailureClass.LINE_ENDING_MISMATCH)
        diff = first_diff_line("b\n", "b\r\n")
        self.assertEqual(diff["expected_eol"], "CRLF")
        self.assertEqual(diff["actual_eol"], "LF")

    def test_known_scorecard_rates_and_recovery_accounting(self) -> None:
        t1 = _sample_task("t1", "incidents")
        t2 = _sample_task("t2", "heldout")
        t3 = _sample_task("t3", "heldout")
        tr1 = score_trial(
            run_id="r", task=t1, regime="greedy", seed=0, is_mock=False, request_ids=["1"],
            attempts=1, first_attempt_exact=True,
            oracle_result=OracleResult(True, "edit", False, None, t1.expected_content, "ok"),
            latency_ms=100.0, prompt_tokens=100, cached_tokens=80, completion_tokens=20,
        )
        tr2 = score_trial(
            run_id="r", task=t2, regime="greedy", seed=0, is_mock=False, request_ids=["2", "3"],
            attempts=2, first_attempt_exact=False,
            oracle_result=OracleResult(True, "edit", False, None, t2.expected_content, "ok"),
            latency_ms=200.0, prompt_tokens=100, cached_tokens=0, completion_tokens=30,
        )
        tr3 = score_trial(
            run_id="r", task=t3, regime="greedy", seed=0, is_mock=False, request_ids=["4"],
            attempts=1, first_attempt_exact=False,
            oracle_result=OracleResult(False, "edit", True, "edit cannot create a file from path alone", t3.input_content, None),
            latency_ms=300.0, prompt_tokens=100, cached_tokens=20, completion_tokens=10,
        )
        card = aggregate_scorecard(
            run_id="r", mode="score", model_id="qwen3.8-flash-next",
            trials=[tr1, tr2, tr3], expected_trials=4, is_mock=False,
        )
        self.assertEqual(card.outcome, Outcome.PARTIAL)
        self.assertEqual(card.exact_pass_rate, 0.6667)
        self.assertEqual(card.first_attempt_exact_rate, 0.3333)
        self.assertEqual(card.recovery_rate, 0.5)
        self.assertEqual(card.cache_hit_rate, 0.3333)
        self.assertIn("PARTIAL".lower(), render_markdown(card).lower())

    def test_zero_trial_scorecard_is_blocked_without_div_by_zero(self) -> None:
        card = aggregate_scorecard(
            run_id="zero", mode="score", model_id="qwen3.8-flash-next",
            trials=[], expected_trials=10, is_mock=False,
        )
        self.assertEqual(card.outcome, Outcome.BLOCKED)
        self.assertIsNone(card.exact_pass_rate)
        self.assertIsNone(card.recovery_rate)
        self.assertIsNone(card.cache_hit_rate)

    def test_compare_scorecards_flags_wins_losses_and_heldout_regressions(self) -> None:
        t1 = _sample_task("t1", "incidents")
        t2 = _sample_task("t2", "heldout")
        base = [
            score_trial(run_id="b", task=t1, regime="greedy", seed=0, is_mock=False, request_ids=[], attempts=1, first_attempt_exact=False, oracle_result=None, latency_ms=1),
            score_trial(run_id="b", task=t2, regime="greedy", seed=0, is_mock=False, request_ids=[], attempts=1, first_attempt_exact=True, oracle_result=OracleResult(True, "edit", False, None, t2.expected_content, "ok"), latency_ms=1),
        ]
        cand = [
            score_trial(run_id="c", task=t1, regime="greedy", seed=0, is_mock=False, request_ids=[], attempts=1, first_attempt_exact=True, oracle_result=OracleResult(True, "edit", False, None, t1.expected_content, "ok"), latency_ms=1),
            score_trial(run_id="c", task=t2, regime="greedy", seed=0, is_mock=False, request_ids=[], attempts=1, first_attempt_exact=False, oracle_result=None, latency_ms=1),
        ]
        diff = compare_scorecards(base, cand)
        self.assertEqual(diff["wins"], ["t1:greedy:seed0"])
        self.assertEqual(diff["losses"], ["t2:greedy:seed0"])
        self.assertEqual(diff["heldout_regressions"], ["t2:greedy:seed0"])

    def test_quality_gate_accepts_a_complete_tie(self) -> None:
        diff = {
            "paired_trials": 23,
            "only_in_baseline": [],
            "only_in_candidate": [],
            "losses": [],
        }
        self.assertEqual(quality_gate_failures(diff), [])

    def test_quality_gate_rejects_a_lost_exact_pass(self) -> None:
        diff = {
            "paired_trials": 23,
            "only_in_baseline": [],
            "only_in_candidate": [],
            "losses": ["inc-02-indent-2to3:greedy:seed0"],
        }
        self.assertEqual(
            quality_gate_failures(diff),
            ["exact-pass regression: inc-02-indent-2to3:greedy:seed0"],
        )

    def test_quality_gate_rejects_a_short_run(self) -> None:
        diff = {"paired_trials": 22, "only_in_baseline": [], "only_in_candidate": [], "losses": []}
        self.assertEqual(quality_gate_failures(diff), ["paired 22 trials, expected 23"])


class WorkerAndReferenceTests(unittest.TestCase):
    def test_worker_mock_protocol_checks_pass(self) -> None:
        res = run_mock_worker_protocol_checks()
        self.assertTrue(res["passed"])

    def test_frame_stream_and_limit_bits(self) -> None:
        segs = [("token", 248045), ("text", "    indented\n"), ("token", 248046)]
        self.assertEqual(decode_frame_stream(encode_frame_stream(segs)), segs)
        self.assertEqual(encode_limit_word(32, preserve_prefix=True, trace_tokens=True), 32 | (1 << 29) | (1 << 28))

    def test_divergence_helpers_report_exact_index(self) -> None:
        self.assertEqual(find_first_token_divergence([1, 2, 3], [1, 9, 3]).index, 1)
        self.assertEqual(find_first_byte_divergence(b"  a", b"   a").index, 2)

    def test_reference_comparison_labels_unavailable_and_drift(self) -> None:
        self.assertEqual(compare_reference_outputs([1], None, runtime_matched=False)["outcome"], Outcome.UNAVAILABLE.value)
        self.assertEqual(compare_reference_outputs([1, 2], [1, 3], runtime_matched=True, reference_name="ref")["attribution"], "runtime_drift")
        self.assertEqual(compare_reference_outputs([1, 2], [1, 2], runtime_matched=True, reference_name="ref")["attribution"], "base_model_behavior")

    def test_stateful_evaluation_detects_missing_cache_hit(self) -> None:
        res = evaluate_stateful_observations(
            [{"scenario_id": "warm-prefix-reuse", "exact_pass": True, "prompt_tokens": 1000, "cached_tokens": 0}]
        )
        self.assertFalse(res["passed"])


if __name__ == "__main__":
    unittest.main()
