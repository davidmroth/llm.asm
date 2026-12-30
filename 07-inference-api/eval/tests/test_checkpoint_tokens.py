"""Checkpoint token recovery uses the rolling filename hash, not snapshot guesses."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blake3_hash import Hasher
from checkpoint_tokens import (
    CHECKSUM_LEN,
    CheckpointError,
    delta_scope,
    live_turn_slice,
    load_live_prefix,
    model_scope,
    prefix_filename,
    read_prefix_tokens,
    recover_depth,
    terminal_depth,
)


def _write_checkpoint(directory: Path, scope: bytes, tokens: list[int], depth: int) -> Path:
    prefix = tokens[:depth]
    name = prefix_filename(scope, prefix, depth)
    path = directory / f"{name}.q4kv"
    payload = b"\x00" * CHECKSUM_LEN + struct.pack(f"<{depth}I", *prefix) + b"snapshot"
    path.write_bytes(payload)
    return path


class CheckpointTokenTests(unittest.TestCase):
    def test_terminal_depth_matches_the_live_119600_prompt(self) -> None:
        self.assertEqual(terminal_depth(119_600), 119_552)

    def test_recover_depth_reads_the_filename_hash(self) -> None:
        scope = Hasher().update(b"scope").digest()
        tokens = [100 + (index % 50) for index in range(1024)]
        with tempfile.TemporaryDirectory() as directory:
            path = _write_checkpoint(Path(directory), scope, tokens, 768)
            self.assertEqual(recover_depth(path, [scope]), 768)
            self.assertEqual(read_prefix_tokens(path, 768), tokens[:768])

    def test_load_live_prefix_reads_both_checkpoint_namespaces(self) -> None:
        tokens = [100 + (index % 50) for index in range(512)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, ple = root / "model", root / "ple"
            model.write_bytes(b"model")
            ple.write_bytes(b"ple")
            raw = model_scope([model, ple])
            for scope in (raw, delta_scope(raw)):
                path = _write_checkpoint(root, scope, tokens, 512)
                self.assertEqual(load_live_prefix(path, model, ple), (512, tokens))

    def test_live_turn_slice_keeps_cached_prefix_and_new_tokens(self) -> None:
        tokens = list(range(2048))
        prompt = live_turn_slice(tokens, 1024, 512)
        self.assertEqual(prompt, tokens[:1536])

    def test_live_turn_slice_rejects_a_short_checkpoint(self) -> None:
        with self.assertRaises(CheckpointError):
            live_turn_slice(list(range(1200)), 1024, 512)
