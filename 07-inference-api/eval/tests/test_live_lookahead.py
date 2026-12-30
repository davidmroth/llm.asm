"""Live grouped checking restores a saved prefix instead of a 4K bench prompt."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blake3_hash import Hasher
from checkpoint_tokens import CHECKSUM_LEN, prefix_filename
from live_lookahead import restore_checkpoint_for, write_token_file
from worker_live_turn import choose_cached


def _write_checkpoint(directory: Path, scope: bytes, tokens: list[int], depth: int) -> Path:
    prefix = tokens[:depth]
    name = prefix_filename(scope, prefix, depth)
    path = directory / f"{name}.q4kv"
    path.write_bytes(b"\x00" * CHECKSUM_LEN + struct.pack(f"<{depth}I", *prefix) + b"snapshot")
    return path


class LiveLookaheadTests(unittest.TestCase):
    def test_choose_cached_keeps_the_live_117760_prefix(self) -> None:
        self.assertEqual(choose_cached(121_088, 117_760, 1_024), 117_760)

    def test_restore_checkpoint_for_selects_the_cached_depth(self) -> None:
        restore = Path("/tmp/restore.q4kv")
        newer = Path("/tmp/newer.q4kv")
        chosen = restore_checkpoint_for([(117_760, restore), (121_088, newer)], 117_760)
        self.assertEqual(chosen, restore)

    def test_restore_checkpoint_for_returns_none_without_that_depth(self) -> None:
        chosen = restore_checkpoint_for([(121_088, Path("/tmp/newer.q4kv"))], 117_760)
        self.assertIsNone(chosen)

    def test_write_token_file_stores_little_endian_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "live.tokens"
            write_token_file(path, [1, 248046])
            self.assertEqual(path.read_bytes(), struct.pack("<2I", 1, 248046))

    def test_a_saved_checkpoint_can_supply_the_cached_restore_file(self) -> None:
        scope = Hasher().update(b"scope").digest()
        tokens = [100 + (index % 50) for index in range(2048)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            restore = _write_checkpoint(root, scope, tokens, 1024)
            chosen = restore_checkpoint_for([(1024, restore)], 1024)
            self.assertEqual(chosen, restore)
