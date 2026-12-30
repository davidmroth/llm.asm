"""Live-shaped scoring keeps only production coding-chat turns."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live_turn import LIVE_CONVERSATION_ID, describe, is_live_shaped, score_history
from worker_live_turn import choose_cached


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": 5003,
        "status": "ok",
        "conversation_id": LIVE_CONVERSATION_ID,
        "prompt": 119_600,
        "cached": 117_760,
        "generated": 4_085,
        "prefill_us": 11_191_037,
        "decode_us": 103_391_633,
        "decode_tokens": 4_084,
    }
    row.update(overrides)
    return row


class LiveTurnTests(unittest.TestCase):
    def test_request_5003_is_a_live_shaped_turn(self) -> None:
        self.assertTrue(is_live_shaped(_row()))

    def test_a_4096_token_bench_is_not_live_shaped(self) -> None:
        self.assertFalse(is_live_shaped(_row(prompt=4096, cached=0, generated=64)))

    def test_a_short_reply_is_not_live_shaped(self) -> None:
        self.assertFalse(is_live_shaped(_row(generated=16)))

    def test_score_history_reports_decode_dominated_live_wait(self) -> None:
        score = score_history([_row(), _row(id=4990, generated=16)])
        self.assertEqual(score.live_shaped, 1)
        self.assertEqual(score.latest.request_id, 5003)
        self.assertTrue(score.latest.decode_dominated)
        self.assertIn("cached 117760", describe(score))
        self.assertIn("generated 4085", describe(score))

    def test_choose_cached_keeps_a_110k_boundary(self) -> None:
        self.assertEqual(choose_cached(121_088, 117_760, 1_024), 117_760)
