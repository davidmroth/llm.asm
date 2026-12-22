"""The split timing check keeps the known token and the 1,035.61 tok/s record."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resident_score import MATCH_TOKEN, parse_resident_log
from split_timing import BASELINE_TOK_S, record_failures, score_logs

SCRIPT = Path(__file__).resolve().parents[1] / "split_timing.py"


def _pass(*, parallel: int, tok_s: float, cold: int = MATCH_TOKEN, warm: int = MATCH_TOKEN) -> str:
    return f"""Expert cache: 15832/24576 experts (64.42% resident, 41744.53 MiB VRAM)
Resident fill: 18000 ms
Cold token: {cold}
Cold parallel: {parallel}
Prefill     : 4096 prompt tokens ({tok_s:.2f} tok/s, TTFT 3800.00 ms)
Warm parallel: {parallel}
First token: {warm}
Expert hits : 81.00% (15650/19321, 3671 HtoD loads)
"""


CONTROL = _pass(parallel=0, tok_s=1011.91)
FASTER = _pass(parallel=1, tok_s=1086.09)
SLOWER = _pass(parallel=1, tok_s=BASELINE_TOK_S)


class SplitTimingTests(unittest.TestCase):
    def test_a_faster_correct_split_is_a_record(self) -> None:
        summaries, failures = score_logs(CONTROL, FASTER)
        self.assertEqual(failures, [])
        self.assertIn("split: fill 18000 ms; warm 1086.09 tok/s", summaries[1])

    def test_the_trusted_record_is_not_beaten_by_a_tie(self) -> None:
        _, failures = score_logs(CONTROL, SLOWER)
        self.assertEqual(
            failures,
            [f"split warm {BASELINE_TOK_S:.2f} tok/s is not above {BASELINE_TOK_S:.2f}"],
        )

    def test_a_wrong_token_is_not_scored_for_speed(self) -> None:
        _, failures = score_logs(CONTROL, _pass(parallel=1, tok_s=1200.00, warm=196))
        self.assertEqual(failures, ["split warm token 196, want 248046"])

    def test_the_control_must_match_before_the_split_is_timed(self) -> None:
        _, failures = score_logs(_pass(parallel=0, tok_s=1011.91, warm=196), None)
        self.assertEqual(failures, ["unsplit warm token 196, want 248046"])

    def test_record_failures_ignore_the_unsplit_speed(self) -> None:
        serial = parse_resident_log(CONTROL)
        split = parse_resident_log(FASTER)
        self.assertEqual(record_failures(serial, split), [])

    def test_command_rejects_a_correct_but_slower_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            serial = Path(directory) / "unsplit.txt"
            split = Path(directory) / "split.txt"
            serial.write_text(CONTROL)
            split.write_text(SLOWER)
            check = subprocess.run(
                [sys.executable, str(SCRIPT), str(serial), str(split)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(check.returncode, 1)
        self.assertIn("is not above 1035.61", check.stderr)


if __name__ == "__main__":
    unittest.main()
