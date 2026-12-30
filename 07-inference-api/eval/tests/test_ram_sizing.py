"""RAM sizing recommends an upgrade only when the Q4 slab does not fit."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ram_sizing import RamSnapshot, recommend, working_set_bytes


def snapshot(**overrides: int | None) -> RamSnapshot:
    values: dict[str, int | None] = {
        "mem_total_bytes": 62 << 30,
        "mem_available_bytes": 8 << 30,
        "expert_slab_bytes": 63 << 30,
        "ple_bytes": 96 << 30,
        "ple_resident_bytes": 1 << 30,
        "model_resident_bytes": 3 << 30,
        "worker_rss_bytes": 4 << 30,
        "api_rss_bytes": 1 << 30,
        "dimm_slots": 2,
        "dimm_populated": 2,
        "max_capacity_bytes": 96 << 30,
    }
    values.update(overrides)
    return RamSnapshot(**values)  # type: ignore[arg-type]


class RamSizingTests(unittest.TestCase):
    def test_ram_upgrade_needs_the_full_q4_slab_plus_reserve(self) -> None:
        measured = snapshot()
        needed = working_set_bytes(measured)
        self.assertGreater(needed, measured.mem_total_bytes)
        advice = recommend(measured)
        self.assertFalse(advice.fits_current)
        self.assertEqual(advice.recommended_bytes, 96 << 30)

    def test_current_ram_is_enough_when_the_working_set_fits(self) -> None:
        advice = recommend(snapshot(mem_total_bytes=96 << 30, expert_slab_bytes=20 << 30))
        self.assertTrue(advice.fits_current)
        self.assertIsNone(advice.recommended_bytes)
