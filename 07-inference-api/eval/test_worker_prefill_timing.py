import io
import unittest
from types import SimpleNamespace

from gpu_math_scores import ScoreError
from prefill_scores import (HEADER, PAYLOAD_BYTES, TIMED_CARD, compare_sides, decode_prefill, judge_overhead,
                            judge_speedup, rank_prefill_kernels, scaled_gpu_ms, summarize)
from worker_decode_compare import word
from worker_decode_timing import PAYLOAD_BYTES as DECODE_BYTES
from worker_prefill_compare import CARD, KEYS
from worker_prefill_timing import execute, read_trailers


def payload(tokens=1000, total=400_000_000):
    first = TIMED_CARD.pack(200_000_000, 100_000_000, 0, 0, 0, 0, 3_000_000, *[0] * 6, 10**9, 80, 60)
    second = TIMED_CARD.pack(0, 0, 100_000_000, 0, 0, 0, 0, 1_000_000, *[0] * 5, 10**9, 20, 15)
    return HEADER.pack(tokens, total, 2 * 10**9, 1, 96, 32, 3) + first + second


def run(side="a", seconds=10.0, gpu_ms=1000.0, digest="same", timed=True):
    return dict(side=side, seconds=seconds, gpu_ms=gpu_ms, digest=digest, timed=timed, tokens=1000,
                report=decode_prefill(payload()))


def trailers():
    card = CARD.pack(0, 0, 0, 0, 0, 10, 5, 0, 0, 0)
    frames = [(b"DEC1", bytes(DECODE_BYTES)), (b"PRE1", payload()), (b"MOE1", card * 4 + bytes(4 * KEYS))]
    return SimpleNamespace(stdout=io.BytesIO(b"".join(m + word(len(p)) + p for m, p in frames)))


class PrefillScoresTest(unittest.TestCase):
    def test_it_decodes_the_engine_layout(self):
        self.assertEqual(PAYLOAD_BYTES, 312)
        report = decode_prefill(payload())
        self.assertEqual(report["cards"][1]["groups_ns"]["disk"], 100_000_000)
        self.assertEqual(report["cards"][1]["gpu_ns"]["experts"], 1_000_000)
        self.assertEqual(report["cards"][0]["cached_picks"], 60)

    def test_it_rejects_groups_that_miss_the_total(self):
        with self.assertRaisesRegex(ScoreError, "add up"):
            decode_prefill(payload(total=1))

    def test_it_scales_sampled_work_to_the_request(self):
        self.assertAlmostEqual(scaled_gpu_ms(decode_prefill(payload()))["projections"], 9.0)
        with self.assertRaisesRegex(ScoreError, "no GPU timing"):
            scaled_gpu_ms(dict(decode_prefill(payload()), sampled_layers=0))

    def test_it_summarizes_reports(self):
        summary = summarize([decode_prefill(payload())])
        self.assertAlmostEqual(summary["tok_s"], 2500)
        self.assertEqual(summary["groups"]["gpu_math"], 0.5)
        self.assertEqual(summary["gpu_work"]["projections"], 0.75)
        self.assertEqual((summary["hit_rate"], summary["expert_gb"], summary["disk_gb"]), (0.75, 2, 2))
        self.assertTrue(summary["explained"])

    def test_it_measures_overhead(self):
        verdict = judge_overhead([run(timed=False), run(seconds=10.1)])
        self.assertAlmostEqual(verdict["overhead"], 0.01)
        self.assertTrue(verdict["acceptable"])
        with self.assertRaisesRegex(ScoreError, "differs"):
            judge_overhead([run(timed=False), run(digest="other")])

    def test_it_keeps_only_exact_measurable_wins(self):
        base = [run(), run(gpu_ms=1010)]
        self.assertTrue(judge_speedup(base, [run(gpu_ms=950)])["keep"])
        self.assertFalse(judge_speedup(base, [run(gpu_ms=1000)])["keep"])
        self.assertFalse(judge_speedup(base, [run(gpu_ms=950, digest="x")])["keep"])

    def test_it_compares_sides(self):
        sides = compare_sides([run("a"), run("b", seconds=5)])
        self.assertEqual(sides["b"]["tok_s"], 200)

    def test_it_ranks_kernels_by_total_time(self):
        rows = [dict(kernel="a", gpu=0, launches=1, ms=1.0), dict(kernel="b", gpu=1, launches=2, ms=3.0)]
        ranked = rank_prefill_kernels(rows)
        self.assertEqual((ranked[0]["kernel"], ranked[0]["share"], ranked[0]["gpu1_ms"]), ("b", 0.75, 3.0))


class PrefillHarnessTest(unittest.TestCase):
    def test_it_reads_trailers_in_order(self):
        report, experts = read_trailers(trailers(), 0, 1000)
        self.assertEqual((report["layers"], experts["hit_rate"]), (96, 0.5))

    def test_it_rejects_a_wrong_token_count(self):
        with self.assertRaisesRegex(ScoreError, "expected 999"):
            read_trailers(trailers(), 0, 999)

    def test_it_dispatches_commands(self):
        session = SimpleNamespace(run=lambda *a: a, overhead=None, profile=None, attempt=None, pair=None)
        self.assertEqual(execute(session, "run none 4096"), ("none", 4096))
        with self.assertRaisesRegex(ValueError, "unknown"):
            execute(session, "nope")


if __name__ == "__main__":
    unittest.main()
