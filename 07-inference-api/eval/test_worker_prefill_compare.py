import io
import struct
import unittest
from types import SimpleNamespace

from worker_decode_compare import CONTROL, PROGRESS, READY, SAMPLE, TOKEN, word
from worker_prefill_compare import CARD, KEYS, continuation, measure, read_metrics, request_lengths


def worker_for(*frames):
    return SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(b"".join(frames)))


def candidate(token):
    return word(SAMPLE) + struct.pack("<fI", 1.0, token)


def telemetry(picks=10, hits=7):
    card = CARD.pack(1, 2, 3, 4, 5, picks, hits, 6, 7, 8)
    decode = CARD.pack(*([123] * 10))
    payload = card * 2 + decode * 2 + bytes(4 * KEYS)
    return b"MOE1" + word(len(payload)) + payload


class WorkerPrefillTest(unittest.TestCase):
    def test_follow_ups_reuse_only_the_previous_checkpoint(self):
        self.assertEqual(list(request_lengths(65536, 3)), [
            (65536, 0), (66304, 65280), (67072, 66048), (67840, 66816)
        ])

    def test_counts_prefill_only_and_excludes_final_decode_input(self):
        worker = worker_for(word(3), word(0), struct.pack("<3I", 100, 101, 102),
                            word(PROGRESS), word(READY), candidate(248046), word(0), telemetry())
        row = measure(worker, CONTROL, 3, 0)
        self.assertEqual(row["grants"], 2)
        self.assertAlmostEqual(row["tok_s"] * row["seconds"], 2)
        self.assertEqual(row["uploads"], 12)
        self.assertEqual(row["hit_rate"], 0.7)
        self.assertNotIn("request_evictions", row)

    def test_stop_token_is_part_of_the_comparison(self):
        worker = worker_for(candidate(42), word(TOKEN), word(42), word(1),
                            candidate(248046), word(0))
        self.assertEqual(continuation(worker), [42, 248046])

    def test_rejects_wrong_prefix_length(self):
        with self.assertRaisesRegex(ValueError, "length/cache 3/0, got 3/1"):
            measure(worker_for(word(3), word(1)), CONTROL, 3, 0)

    def test_rejects_unexpected_selected_token(self):
        with self.assertRaisesRegex(ValueError, "differs from trace"):
            continuation(worker_for(candidate(42), word(TOKEN), word(43)))

    def test_reports_eviction_counts_only_when_negotiated(self):
        churn = b"EVC1" + word(4 * KEYS) + word(19) + bytes(4 * KEYS - 4)
        self.assertEqual(read_metrics(worker_for(telemetry(), churn), 3 << 30)["request_evictions"], 19)

    def test_rejects_invalid_telemetry_counts(self):
        with self.assertRaisesRegex(ValueError, "route counts: 14/10"):
            read_metrics(worker_for(telemetry(picks=5)), CONTROL)

    def test_missing_eviction_trailer_is_not_zero_churn(self):
        with self.assertRaisesRegex(EOFError, "0/4 bytes"):
            read_metrics(worker_for(telemetry()), 3 << 30)
