"""The GPU scorecard check accepts a clean dual-GPU read and rejects the misses."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_check import (
    SERIAL_SPEED,
    SERIAL_TOKEN,
    SPLIT_SPEED,
    SPLIT_TOKEN,
    score_logs,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SERIAL_PASS = (FIXTURES / "gpu-serial-pass.txt").read_text()
SPLIT_PASS = (FIXTURES / "gpu-split-pass.txt").read_text()

COLD_196 = SERIAL_PASS.replace("Cold token: 248046", "Cold token: 196")
SLOW = SERIAL_PASS.replace("1335.85 tok/s", "85.15 tok/s")
SERIAL_AS_SPLIT = SPLIT_PASS.replace("Cold parallel: 1", "Cold parallel: 0").replace(
    "Warm parallel: 1", "Warm parallel: 0"
)


def _by_id(serial: str | None, split: str | None) -> dict[str, object]:
    return {row.test_id: row for row in score_logs(serial, split)}


class GpuCheckTests(unittest.TestCase):
    def test_gpu_serial_and_split_pass_logs_clear_every_row(self) -> None:
        rows = _by_id(SERIAL_PASS, SPLIT_PASS)
        self.assertTrue(all(row.passed for row in rows.values()))
        self.assertEqual(set(rows), {SERIAL_TOKEN, SERIAL_SPEED, SPLIT_TOKEN, SPLIT_SPEED})

    def test_gpu_cold_token_196_fails_the_serial_token_row(self) -> None:
        rows = _by_id(COLD_196, SPLIT_PASS)
        self.assertFalse(rows[SERIAL_TOKEN].passed)
        self.assertIn("cold token 196, want 248046", rows[SERIAL_TOKEN].reason)
        self.assertTrue(rows[SPLIT_TOKEN].passed)

    def test_gpu_slow_prefill_fails_the_serial_speed_row(self) -> None:
        rows = _by_id(SLOW, SPLIT_PASS)
        self.assertFalse(rows[SERIAL_SPEED].passed)
        self.assertIn("85.15 tok/s is not above 550", rows[SERIAL_SPEED].reason)
        self.assertTrue(rows[SERIAL_TOKEN].passed)

    def test_gpu_split_requires_both_cards(self) -> None:
        rows = _by_id(SERIAL_PASS, SERIAL_AS_SPLIT)
        self.assertFalse(rows[SPLIT_TOKEN].passed)
        self.assertIn("split schedule flags were not 1 on both passes", rows[SPLIT_TOKEN].reason)

    def test_gpu_missing_split_log_fails_the_split_rows(self) -> None:
        rows = _by_id(SERIAL_PASS, None)
        self.assertTrue(rows[SERIAL_TOKEN].passed)
        self.assertFalse(rows[SPLIT_TOKEN].passed)
        self.assertFalse(rows[SPLIT_SPEED].passed)
        self.assertIn("split log is missing", rows[SPLIT_TOKEN].reason)


if __name__ == "__main__":
    unittest.main()
