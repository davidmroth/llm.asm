#!/usr/bin/env python3
"""Unit tests for the vision peak measurement helpers."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from measure_vision_peak import (
    LIVE_HEIGHT,
    LIVE_PIXELS,
    LIVE_WIDTH,
    expected_output_bytes,
    live_frame,
    parse_used_mib,
)


class MeasureVisionPeakTests(unittest.TestCase):
    def test_it_parses_nvidia_smi_used_memory(self):
        self.assertEqual(parse_used_mib("171\n173\n"), [171, 173])

    def test_it_rejects_an_empty_nvidia_smi_sample(self):
        with self.assertRaises(ValueError):
            parse_used_mib("\n")

    def test_it_builds_a_live_cap_rgb_frame(self):
        frame = live_frame()
        header = LIVE_WIDTH.to_bytes(4, "little") + LIVE_HEIGHT.to_bytes(4, "little")
        self.assertEqual(frame[:8], header)
        self.assertEqual(len(frame), 8 + LIVE_PIXELS * 3)
        self.assertEqual(LIVE_PIXELS, 2_073_600)

    def test_it_expects_one_merged_token_per_32_pixel_square(self):
        self.assertEqual(expected_output_bytes(), (LIVE_PIXELS // 1024) * 2560 * 2)


if __name__ == "__main__":
    unittest.main()
