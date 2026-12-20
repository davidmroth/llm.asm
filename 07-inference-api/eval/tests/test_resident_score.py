"""The resident-prefill gate accepts the recorded second pass and rejects the others."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resident_score import ResidentLogError, gate_failures, parse_resident_log

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SCRIPT = Path(__file__).resolve().parent.parent / "run-resident-prefill.sh"
RECORDED_PASS = (FIXTURES / "resident-pass.txt").read_text()

THRASH = """\
Expert cache: 15832/24576 experts (64.42% resident, 41744.53 MiB VRAM)
Resident fill: 0 ms
Prefill     : 4096 prompt tokens (46.81 tok/s, TTFT 87505.11 ms)
First token: 248046
Expert hits : 2.06% (400/19417, 19017 HtoD loads)
"""

WRONG_TOKEN = """\
Expert cache: 15832/24576 experts (64.42% resident, 41744.53 MiB VRAM)
Resident fill: 62641 ms
Prefill     : 4096 prompt tokens (628.91 tok/s, TTFT 6512.89 ms)
First token: 196
Expert hits : 80.69% (15595/19326, 3731 HtoD loads)
"""

COLD_ONLY = """\
Expert cache: 15832/24576 experts (64.42% resident, 41744.53 MiB VRAM)
Prefill     : 4096 prompt tokens (46.81 tok/s, TTFT 87505.11 ms)
First token: 248046
Expert hits : 2.06% (400/19417, 19017 HtoD loads)
"""


class ResidentScoreTests(unittest.TestCase):
    def test_recorded_second_pass_clears_the_gate(self) -> None:
        report = parse_resident_log(RECORDED_PASS)
        self.assertEqual(gate_failures(report), [])
        self.assertEqual(report.fill_ms, 62641)
        self.assertEqual(report.prefill_tok_s, 628.91)
        self.assertEqual(report.first_token, 248046)
        self.assertEqual(report.copies, 3731)
        self.assertEqual(report.slots, 15832)

    def test_thrash_run_is_rejected_for_speed_and_hits(self) -> None:
        failures = gate_failures(parse_resident_log(THRASH))
        self.assertIn("prefill 46.81 tok/s is not above 550", failures)
        self.assertIn("scored hit rate 2.06% is below 50%", failures)

    def test_wrong_token_is_rejected(self) -> None:
        failures = gate_failures(parse_resident_log(WRONG_TOKEN))
        self.assertEqual(failures, ["first token 196, want 248046"])

    def test_cold_log_without_a_fill_line_is_rejected(self) -> None:
        failures = gate_failures(parse_resident_log(COLD_ONLY))
        self.assertIn("resident fill was not printed on its own line", failures)

    def test_hit_counts_must_add_up(self) -> None:
        broken = RECORDED_PASS.replace("15595/19326", "15595/19327")
        with self.assertRaises(ResidentLogError) as caught:
            parse_resident_log(broken)
        self.assertIn("hits 15595 plus copies 3731", str(caught.exception))

    def test_check_log_script_accepts_the_recorded_pass(self) -> None:
        completed = subprocess.run(
            ["bash", str(SCRIPT), "--check-log", str(FIXTURES / "resident-pass.txt")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("628.91 tok/s", completed.stdout)
        self.assertIn("token 248046", completed.stdout)

    def test_check_log_script_rejects_the_thrash_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resident-thrash.log"
            path.write_text(THRASH)
            completed = subprocess.run(
                ["bash", str(SCRIPT), "--check-log", str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 1)
        self.assertIn("not above 550", completed.stderr)


if __name__ == "__main__":
    unittest.main()
