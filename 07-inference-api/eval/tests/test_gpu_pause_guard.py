"""Exclusive GPU pauses stay blocked while the live chat is active."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_pause_guard import PauseBlocked, live_chat_is_active, require_exclusive_gpu_pause
from live_turn import LIVE_CONVERSATION_ID

EVAL = Path(__file__).resolve().parent.parent
SCRIPTS = (
    "run-gpu-check.sh",
    "run-decode-timing.sh",
    "run-split-timing.sh",
    "run-split-match.sh",
    "run-resident-prefill.sh",
)


def _dashboard(*, queued_at_s: int, busy: bool = False) -> dict[str, object]:
    return {
        "queue": {"active_count": 1 if busy else 0, "pending": 0, "active": None},
        "history": [
            {
                "id": 5009,
                "conversation_id": LIVE_CONVERSATION_ID,
                "queued_at_s": queued_at_s,
                "status": "error",
            }
        ],
    }


class GpuPauseGuardTests(unittest.TestCase):
    def test_a_recent_live_chat_request_blocks_the_pause(self) -> None:
        dashboard = _dashboard(queued_at_s=1_000)
        self.assertTrue(live_chat_is_active(dashboard, now=1_100, idle_seconds=3_600))
        with self.assertRaises(PauseBlocked):
            require_exclusive_gpu_pause(dashboard, now=1_100, idle_seconds=3_600)

    def test_an_approved_pause_is_allowed_while_the_chat_is_active(self) -> None:
        require_exclusive_gpu_pause(_dashboard(queued_at_s=1_000), approved=True, now=1_100)

    def test_an_idle_chat_and_empty_queue_allow_the_pause(self) -> None:
        dashboard = _dashboard(queued_at_s=1_000)
        self.assertFalse(live_chat_is_active(dashboard, now=10_000, idle_seconds=3_600))
        require_exclusive_gpu_pause(dashboard, now=10_000, idle_seconds=3_600)

    def test_a_busy_queue_blocks_the_pause(self) -> None:
        with self.assertRaises(PauseBlocked):
            require_exclusive_gpu_pause(_dashboard(queued_at_s=1, busy=True), now=10_000)

    def test_exclusive_gpu_scripts_call_the_pause_guard(self) -> None:
        missing = [
            name
            for name in SCRIPTS
            if "gpu_pause_guard.py" not in (EVAL / name).read_text(encoding="utf-8")
        ]
        self.assertEqual(missing, [])
