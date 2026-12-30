"""Sweep scoring keeps exact Q4 IDs and the 8 GiB RAM reserve."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ram_prefetch_sweep import (
    LEAVE_BYTES,
    SweepError,
    SweepRun,
    candidate_beats_baseline,
    choose_winner,
    ids_match,
    keeps_ram_reserve,
    ofat_cases,
    parse_cli_log,
)


LOG = """
First token: 20773
Decode speed: 50.00 tok/s (20.00 ms/tok, 4 tokens)
Write GPU 0 ns: 10 1 1 1 1
Write GPU 1 ns: 20 1 1 1 1
Decode RAM prefetch: 9 prefill=3 hits=4 wasted=5
Generated token IDs: 20773 11 12 13
"""


def run(label: str, ids: tuple[int, ...], reads: int, drive: int, available: int = LEAVE_BYTES) -> SweepRun:
    return SweepRun(
        label=label,
        decay=64,
        cap=64,
        lookahead=1,
        heat=1,
        first_token=ids[0],
        decode_tok_s=50.0,
        tokens=len(ids),
        generated_ids=ids,
        drive_wait_ns=drive,
        decode_read_bytes=reads,
        decode_major_faults=1,
        decode_minor_faults=2,
        mem_available_bytes=available,
        prefetch_issued=9,
        prefetch_hits=4,
        prefetch_wasted=5,
    )


class RamPrefetchSweepTests(unittest.TestCase):
    def test_it_parses_ids_drive_wait_and_prefetch_counts(self) -> None:
        parsed = parse_cli_log(LOG)
        self.assertEqual(parsed["generated_ids"], (20773, 11, 12, 13))
        self.assertEqual(parsed["drive_wait_ns"], 30)
        self.assertEqual(parsed["prefetch_hits"], 4)

    def test_it_rejects_a_log_without_generated_ids(self) -> None:
        with self.assertRaises(SweepError):
            parse_cli_log("First token: 1\nDecode speed: 1.00 tok/s (1.00 ms/tok, 1 tokens)\n")

    def test_it_requires_exact_generated_ids(self) -> None:
        self.assertTrue(ids_match((1, 2), (1, 2)))
        self.assertFalse(ids_match((1, 2), (1, 3)))

    def test_it_keeps_the_eight_gib_reserve(self) -> None:
        self.assertTrue(keeps_ram_reserve(LEAVE_BYTES))
        self.assertFalse(keeps_ram_reserve(LEAVE_BYTES - 1))

    def test_it_rejects_a_faster_run_that_changes_token_ids(self) -> None:
        baseline = run("baseline", (1, 2, 3), 100, 50)
        candidate = run("cap-8", (1, 2, 9), 10, 10)
        self.assertFalse(candidate_beats_baseline(baseline, candidate))

    def test_it_accepts_matching_ids_with_fewer_decode_reads(self) -> None:
        baseline = run("baseline", (1, 2, 3), 100, 50)
        candidate = run("decay-128", (1, 2, 3), 80, 50)
        self.assertTrue(candidate_beats_baseline(baseline, candidate))

    def test_it_keeps_baseline_when_no_candidate_wins(self) -> None:
        baseline = run("baseline", (1, 2), 100, 50)
        slower = run("heat-4", (1, 2), 120, 60)
        self.assertEqual(choose_winner([baseline, slower]).label, "baseline")

    def test_score_dir_ignores_prepare_json_without_generated_ids(self) -> None:
        from ram_prefetch_sweep import load_run
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "live-prepare.json").write_text('{"cached": 117760}', encoding="utf-8")
            payload = run("baseline", (1, 2), 100, 50).__dict__.copy()
            payload["generated_ids"] = [1, 2]
            (directory / "baseline.json").write_text(json.dumps(payload), encoding="utf-8")
            loaded = [
                load_run(path)
                for path in sorted(directory.glob("*.json"))
                if "generated_ids" in json.loads(path.read_text(encoding="utf-8"))
            ]
            self.assertEqual([item.label for item in loaded], ["baseline"])

    def test_ofat_cases_include_the_plan_knobs_once(self) -> None:
        labels = [case["label"] for case in ofat_cases()]
        self.assertEqual(labels[0], "baseline")
        self.assertIn("decay-32", labels)
        self.assertIn("cap-8", labels)
        self.assertIn("lookahead-4", labels)
        self.assertIn("heat-2", labels)
        self.assertEqual(len(labels), len(set(labels)))


if __name__ == "__main__":
    unittest.main()
