"""Protocol and workload checks without a model or GPU."""

import io
import struct
import unittest
from unittest.mock import patch

from prefill_replay import ReplayError, Worker, check_parity, workloads


def simulated_worker(*words):
    reply = b"Q4D3" + struct.pack(f"<{len(words) + 1}i", 524288, *words)
    return Worker(io.BytesIO(reply), io.BytesIO())


class PrefillReplayTests(unittest.TestCase):
    def test_followups_reuse_the_exact_saved_boundary(self):
        cases = list(workloads(tuple(range(92000)), (20, 21)))
        self.assertEqual([(len(tokens), cached) for _, tokens, cached in cases],
                         [(4096, 0), (36419, 0), (44971, 36352), (80003, 0), (88555, 79872)])
        for (_, previous, _), (_, current, cached) in zip(cases, cases[1:]):
            boundary = (len(previous) - 8) & -256
            self.assertEqual(previous[:boundary] == current[:boundary], bool(cached))

    def test_short_corpus_is_rejected(self):
        with self.assertRaisesRegex(ReplayError, "88,800"):
            next(workloads((0,), (20,)))

    def test_tokenizer_cancel_does_not_consume_next_response(self):
        worker = simulated_worker(2, 0, 33, 44, 1, 0, 22)
        self.assertEqual(worker.tokenize("first"), (33, 44))
        self.assertEqual(worker.tokenize("second"), (22,))

    def test_only_prefill_intervals_are_timed(self):
        worker = simulated_worker(4, 0, 1, 2, 3, 4, -1, -1, -4, 7, 1, -4, 8, 1, 0)
        with patch("prefill_replay.perf_counter", side_effect=[10, 11, 13]):
            sample = worker.run((1, 2, 3, 4), 0)
        self.assertEqual(sample["progress"], [1, 3])
        self.assertEqual(sample["tokens_per_second"], 1)
        self.assertEqual(sample["output"], [7, 8])

    def test_full_trace_ends_with_zero_without_reading_the_next_request(self):
        trace = (-4, 7, 1) * 96
        worker = simulated_worker(2, 0, 1, 2, -1, *trace, 2, 0, 3, 4, -1, -4, 9, 1, 0)
        self.assertEqual(worker.run((1, 2), 0)["output"], [7] * 96)
        # One prefill grant, 96 decode grants, then cancellation without an ACK.
        grants = worker.writer.getvalue()[-98 * 4:]
        self.assertEqual(struct.unpack("<98I", grants), (1,) * 97 + (0,))
        self.assertEqual(worker.run((3, 4), 0)["output"], [9])

    def test_early_stop_does_not_send_an_extra_cancellation(self):
        worker = simulated_worker(2, 0, 1, 2, -1, -4, 7, 1, 0)
        self.assertEqual(worker.run((1, 2), 0)["output"], [7])
        self.assertEqual(worker.writer.getvalue()[-4:], struct.pack("<I", 1))

    def test_unexpected_cache_miss_invalidates_timing(self):
        with self.assertRaisesRegex(ReplayError, "reused 0, expected 1"):
            simulated_worker(2, 0, 7, 8).run((7, 8), 1)

    def test_empty_generation_does_not_pass_parity(self):
        with self.assertRaisesRegex(ReplayError, "missing generation"):
            simulated_worker(2, 0, 7, 8, -1, 0).run((7, 8), 0)

    def test_matching_first_token_alone_is_not_parity(self):
        row = dict(case="fresh", prompt=2, cached=0, input_hash="reference", output=[10, 11])
        with self.assertRaisesRegex(ReplayError, "output differs"):
            check_parity(row, dict(row, output=[10, 12]))

    def test_different_prompt_with_identical_length_is_not_comparable(self):
        row = dict(case="fresh", prompt=2, cached=0, input_hash="reference", output=[10])
        with self.assertRaisesRegex(ReplayError, "input_hash differs"):
            check_parity(row, dict(row, input_hash="other"))
