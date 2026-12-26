"""Each official CPU check has a stable id and a catalog name."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from harness.oracle import host_eval_dir, host_pi_dir
from named_checks import discover_cpu_checks, discover_harness_checks, discover_python_checks
from scorecard.catalog import load_catalog, suite_title, test_description, test_title


class NamedCheckTests(unittest.TestCase):
    def test_python_discovery_finds_unit_and_prefill_checks(self) -> None:
        checks = discover_python_checks(EVAL_DIR)
        ids = [check.test_id for check in checks]
        self.assertIn("test_it_fails_a_repeated_twelve_word_loop", ids)
        self.assertIn("test_followups_reuse_the_exact_saved_boundary", ids)
        self.assertNotIn("test_it_passes_a_quoted_bash_command", ids)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(len(ids), 120)
        groups = {check.test_id: check.group for check in checks}
        self.assertEqual(groups["test_it_fails_a_repeated_twelve_word_loop"], "eval-unit")
        self.assertEqual(groups["test_followups_reuse_the_exact_saved_boundary"], "prefill-replay")

    def test_harness_discovery_names_handoff_mutation_and_mock_checks(self) -> None:
        ids = [check.test_id for check in discover_harness_checks(EVAL_DIR)]
        self.assertIn("handoff-var-spaces-00", ids)
        self.assertIn("handoff-inc-01-indent-6to7", ids)
        self.assertIn("handoff-held-jsx-angles", ids)
        self.assertIn("mutation-plus_one_space", ids)
        self.assertIn("mock-frame_roundtrip_whitespace_unicode", ids)
        self.assertEqual(len(ids), 36)

    def test_every_cpu_check_has_a_human_name_and_description(self) -> None:
        missing = [
            check.test_id
            for check in discover_cpu_checks(EVAL_DIR)
            if test_title(check.test_id) == check.test_id or not test_description(check.test_id)
        ]
        self.assertEqual(missing, [])

    def test_eval_checks_can_launch_from_the_scorecard(self) -> None:
        catalog = load_catalog()
        self.assertEqual(suite_title("eval-checks"), "Eval checks")
        self.assertEqual(suite_title("greedy-23"), "Greedy 23")
        self.assertTrue(catalog["suites"]["eval-checks"]["launch_from_scorecard"])
        self.assertEqual(catalog["suites"]["eval-checks"]["launch_script"], "run-eval-checks.sh")
        self.assertTrue(catalog["suites"]["all-tests"]["launch_from_scorecard"])
        self.assertEqual(catalog["suites"]["all-tests"]["launch_script"], "run-all-tests.sh")
        self.assertTrue(catalog["suites"]["greedy-23"]["launch_from_scorecard"])
        self.assertTrue(catalog["suites"]["fast-suite"]["launch_from_scorecard"])

    def test_oracle_host_paths_prefer_an_existing_eval_and_pi_tree(self) -> None:
        self.assertTrue(Path(host_eval_dir(EVAL_DIR)).is_dir())
        self.assertTrue((Path(host_eval_dir(EVAL_DIR)) / "pi_oracle.mjs").is_file())
        pi_dir = Path(host_pi_dir(Path("/missing-pi")))
        self.assertTrue((pi_dir / "lib" / "strict-tool-arguments.mjs").is_file())


if __name__ == "__main__":
    unittest.main()
