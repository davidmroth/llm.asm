import io
import struct
import unittest
from types import SimpleNamespace

from worker_decode_compare import word
from worker_snapshot_compare import (
    Layout, Snapshot, SnapshotMismatch, boundary, capture, merge_delta, trial_lengths, unrelated_prompt, write_stream,
)


def worker_for(*frames):
    return SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(b"".join(frames)))


def layout_bytes(recurrent, slices, tail):
    return struct.pack(f"<QI{len(slices) + 1}Q", recurrent, len(slices), *slices, tail)


def stream(payload):
    return word(len(payload)) + payload + word(0)


class SnapshotCompareTest(unittest.TestCase):
    def test_it_merges_each_slice_after_its_base(self):
        base = Snapshot(256, b"R1" + b"KK" + b"VV" + b"T1", Layout(2, [2, 2], 2))
        merged, layout = merge_delta(base, b"R2kvT2", Layout(2, [1, 1], 2))
        self.assertEqual(merged, b"R2KKkVVvT2")
        self.assertEqual(layout, Layout(2, [3, 3], 2))

    def test_it_requests_a_delta_from_the_previous_depth(self):
        base = Snapshot(256, b"RKT", Layout(1, [1], 1))
        worker = worker_for(word(512), layout_bytes(1, [1], 1), stream(b"rkt"))
        snapshot = capture(worker, True, base)
        self.assertEqual(worker.stdin.getvalue(), word(256))
        self.assertEqual((snapshot.payload, snapshot.wire_bytes), (b"rKkt", 3))

    def test_it_reads_legacy_snapshots_without_replying(self):
        worker = worker_for(word(256), stream(b"raw"))
        self.assertEqual(capture(worker, False, None).payload, b"raw")
        self.assertEqual(worker.stdin.getvalue(), b"")

    def test_it_rejects_a_stream_shorter_than_its_layout(self):
        worker = worker_for(word(256), layout_bytes(4, [1], 1), stream(b"abc"))
        with self.assertRaises(SnapshotMismatch):
            capture(worker, True, None)

    def test_it_rejects_leftover_restore_bytes(self):
        with self.assertRaises(SnapshotMismatch):
            write_stream(worker_for(word(2), word(0)), b"abc")

    def test_follow_ups_extend_past_the_previous_checkpoint(self):
        first, second = trial_lengths(32768, 1024, 1)
        self.assertLess(boundary(first), boundary(second))

    def test_it_keeps_the_prompt_length_when_forgetting_a_prefix(self):
        prompt = unrelated_prompt(8192)
        self.assertEqual(len(prompt), 8192)
        self.assertEqual(prompt[0], prompt[300])


if __name__ == "__main__":
    unittest.main()
