"""BLAKE3 hashes used by prefix checkpoints match the published vectors."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blake3_hash import Hasher, hash_bytes


class Blake3HashTests(unittest.TestCase):
    def test_empty_input_matches_the_blake3_vector(self) -> None:
        self.assertEqual(
            hash_bytes(b"").hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        )

    def test_abc_matches_the_blake3_vector(self) -> None:
        self.assertEqual(
            hash_bytes(b"abc").hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
        )

    def test_incremental_update_matches_a_single_hash(self) -> None:
        hasher = Hasher()
        hasher.update(b"ab")
        hasher.update(b"c")
        self.assertEqual(hasher.digest(), hash_bytes(b"abc"))
