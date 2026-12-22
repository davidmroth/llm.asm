"""The split match accepts only the known 4,096-token answer on both passes."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resident_score import ResidentLogError
from split_match import MATCH_TOKEN, SplitMatchError, match_failures

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RECORDED = (FIXTURES / "resident-pass.txt").read_text()


def _pass(*, parallel: int, cold: int = MATCH_TOKEN, warm: int = MATCH_TOKEN) -> str:
    return f"""Expert cache: 15832/24576 experts (64.42% resident, 41744.53 MiB VRAM)
Resident fill: 62641 ms
Cold token: {cold}
Cold parallel: {parallel}
Prefill     : 4096 prompt tokens (628.91 tok/s, TTFT 6512.89 ms)
Warm parallel: {parallel}
First token: {warm}
Expert hits : 80.69% (15595/19326, 3731 HtoD loads)
"""


CONTROL = _pass(parallel=0)
SPLIT = _pass(parallel=1)


class SplitMatchTests(unittest.TestCase):
    def test_same_known_token_matches(self) -> None:
        self.assertEqual(match_failures(CONTROL, SPLIT), [])

    def test_a_different_split_token_is_rejected(self) -> None:
        failures = match_failures(CONTROL, _pass(parallel=1, warm=196))
        self.assertEqual(failures, ["split warm token 196, want 248046"])

    def test_a_wrong_unsplit_token_is_rejected(self) -> None:
        failures = match_failures(_pass(parallel=0, warm=196), _pass(parallel=1, warm=196))
        self.assertEqual(
            failures,
            ["unsplit warm token 196, want 248046", "split warm token 196, want 248046"],
        )

    def test_cold_disagreement_cannot_hide_behind_a_correct_replay(self) -> None:
        failures = match_failures(CONTROL, _pass(parallel=1, cold=196))
        self.assertEqual(failures, ["split cold token 196, want 248046"])

    def test_a_serial_fallback_is_not_a_split_match(self) -> None:
        self.assertEqual(match_failures(CONTROL, CONTROL), [
            "split cold parallel flag 0, want 1",
            "split warm parallel flag 0, want 1",
        ])

    def test_historical_log_cannot_prove_cold_parity(self) -> None:
        self.assertIn("unsplit missing cold pass", match_failures(RECORDED))

    def test_control_command_stops_on_the_wrong_warm_token(self) -> None:
        script = Path(__file__).resolve().parents[1] / "split_match.py"
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "control.txt"
            log.write_text(_pass(parallel=0, warm=196))
            check = subprocess.run([sys.executable, str(script), "--control", str(log)],
                                   capture_output=True, text=True, check=False)
        self.assertEqual(check.returncode, 1)
        self.assertEqual(check.stderr.strip(), "unsplit warm token 196, want 248046")

    def test_a_short_prompt_is_rejected(self) -> None:
        short = CONTROL.replace("4096 prompt tokens", "128 prompt tokens", 1)
        failures = match_failures(short, SPLIT)
        self.assertEqual(failures, ["unsplit read 128 tokens, want 4096"])

    def test_a_broken_log_names_which_pass(self) -> None:
        with self.assertRaises(SplitMatchError) as caught:
            match_failures("not a log", RECORDED)
        self.assertIn("unsplit log", str(caught.exception))
        self.assertIsInstance(caught.exception.__cause__, ResidentLogError)


if __name__ == "__main__":
    unittest.main()
