"""Grouped Q4 speed counts only after every token matches serial decode."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grouped_decode_gate import describe, score_log

MISMATCH_LOG = """
Expert lookahead mode=3 inputs=64 matches=64 prefix=64 hits=1 uploads=1 staged_early=0 bytes=1 tok/s=30.31
Expert lookahead mode=4 inputs=64 matches=62 prefix=13 hits=1 uploads=1 staged_early=0 bytes=1 tok/s=51.76 mismatch_at=13 predicted=6379 expected=264
Expert lookahead mode=5 inputs=64 matches=62 prefix=13 hits=1 uploads=1 staged_early=0 bytes=1 tok/s=50.80 mismatch_at=13 predicted=6379 expected=264
"""

MATCH_LOG = """
Expert lookahead mode=3 inputs=64 matches=64 prefix=64 hits=1 uploads=1 staged_early=0 bytes=1 tok/s=30.31
Expert lookahead mode=5 inputs=64 matches=64 prefix=64 hits=1 uploads=1 staged_early=0 bytes=1 tok/s=50.80
"""


class GroupedDecodeGateTests(unittest.TestCase):
    def test_the_known_grouped_mismatch_does_not_count_speed(self) -> None:
        gate = score_log(MISMATCH_LOG, 4096)
        self.assertFalse(gate.grouped_exact)
        self.assertFalse(gate.speed_counted)
        self.assertEqual(gate.first_mismatch_at, 13)
        self.assertEqual(gate.predicted, 6379)
        self.assertEqual(gate.expected, 264)
        self.assertIn("does not count", describe(gate))

    def test_an_exact_match_at_4096_still_does_not_count_live_speed(self) -> None:
        gate = score_log(MATCH_LOG, 4096)
        self.assertTrue(gate.grouped_exact)
        self.assertFalse(gate.speed_counted)
        self.assertIn("below the live", gate.reason)

    def test_an_exact_match_at_live_context_counts_speed(self) -> None:
        gate = score_log(MATCH_LOG, 117_760)
        self.assertTrue(gate.speed_counted)
        self.assertEqual(gate.grouped_tok_s, 50.80)
