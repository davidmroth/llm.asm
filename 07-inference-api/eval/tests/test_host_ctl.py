"""Unit tests for the GPU-host helpers used by the greedy 2-way script."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from host_ctl import descendant_pids, flock_pid, gpus_are_idle, is_worker_command, parse_used_mib


class HostControlTests(unittest.TestCase):
    def test_parse_used_mib_reads_one_value_per_gpu(self) -> None:
        self.assertEqual(parse_used_mib("23874\n23874\n"), [23874, 23874])

    def test_gpus_are_idle_requires_every_card_under_the_limit(self) -> None:
        self.assertFalse(gpus_are_idle([1, 23874], 2048))
        self.assertTrue(gpus_are_idle([1, 14], 2048))

    def test_flock_pid_matches_the_inode_field(self) -> None:
        text = "35: FLOCK  ADVISORY  WRITE 830001 fe:00:78653959 0 EOF\n"
        self.assertEqual(flock_pid(text, 78653959), 830001)
        self.assertIsNone(flock_pid(text, 1))

    def test_descendant_pids_lists_children_before_parents(self) -> None:
        self.assertEqual(descendant_pids(1, {2: 1, 3: 2, 4: 1}), [3, 2, 4])

    def test_is_worker_command_matches_the_worker_binary_name(self) -> None:
        self.assertTrue(is_worker_command(["/opt/releases/prefill-overlap/flash-next-worker", "model"]))
        self.assertFalse(is_worker_command(["/opt/releases/gpu-check-scorecard/inference-api"]))


if __name__ == "__main__":
    unittest.main()
