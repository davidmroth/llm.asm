import io
import unittest
from types import SimpleNamespace

from worker_decode_compare import word
from worker_decode_timing import (
    HEADER, IM_START, PAYLOAD_BYTES, TIMED_CARD, TimingCheckFailed, decode_report, overhead,
    read_reports, summarize, trim_to_turn,
)
from worker_prefill_compare import CARD, KEYS


def payload(tokens=10, total=300):
    first = TIMED_CARD.pack(0, 0, 200, *[0] * 6, 50, 0, 0, 0, 0, 3000)
    second = TIMED_CARD.pack(0, 0, 0, 100, *[0] * 5, 0, 50, 0, 0, 0, 5000)
    return HEADER.pack(tokens, total, 4096, 1, 1, 32) + first + second


def run(timed, seconds, digest="same"):
    rows = [dict(decode_timing=decode_report(payload()))]
    return dict(timed=timed, seconds=seconds, sha256=digest, rows=rows)


def trailers(report):
    frames = [(b"DEC1", report), (b"MOE1", bytes(4 * CARD.size + 4 * KEYS)), (b"EVC1", bytes(4 * KEYS))]
    return SimpleNamespace(stdout=io.BytesIO(b"".join(m + word(len(p)) + p for m, p in frames)))


class DecodeTimingHarnessTest(unittest.TestCase):
    def test_it_decodes_the_engine_layout(self):
        self.assertEqual(PAYLOAD_BYTES, 288)
        report = decode_report(payload())
        self.assertEqual(report["cards"][1]["groups_ns"]["experts"], 100)
        self.assertEqual(report["cards"][1]["gpu_ns"]["full_attention"], 50)
        self.assertEqual(report["disk_read_bytes"], 4096)

    def test_it_rejects_groups_that_miss_the_total(self):
        with self.assertRaisesRegex(TimingCheckFailed, "add up"):
            decode_report(payload(total=301))

    def test_it_rejects_timing_in_an_untimed_reply(self):
        with self.assertRaisesRegex(TimingCheckFailed, "expected 0"):
            read_reports(trailers(payload()), False, 10)

    def test_it_reads_all_trailers(self):
        worker = trailers(payload())
        read_reports(worker, True, 10)
        self.assertEqual(worker.stdout.read(), b"")

    def test_it_measures_overhead_across_both_orders(self):
        passes = [run(False, 100), run(True, 101), run(True, 101), run(False, 100)]
        self.assertAlmostEqual(overhead(passes), 0.01)

    def test_it_rejects_changed_output(self):
        with self.assertRaisesRegex(TimingCheckFailed, "output changed"):
            overhead([run(False, 1), run(True, 1, "other")])

    def test_it_summarizes_only_timed_passes(self):
        summary = summarize([run(False, 1), run(True, 1)])
        self.assertEqual(summary["tokens"], 10)
        self.assertEqual(summary["groups"]["gpu_wait"], 0.6667)
        self.assertEqual(summary["capacity"], [3000, 5000])

    def test_it_cuts_before_the_last_turn(self):
        self.assertEqual(trim_to_turn([IM_START, 5, IM_START, 6]), [IM_START, 5])


if __name__ == "__main__":
    unittest.main()
