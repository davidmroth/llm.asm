import contextlib
import hashlib
import io
import struct
import unittest
from types import SimpleNamespace

from gpu_math_scores import ScoreError, compare_builds, compare_pairs, judge, rank_features, rank_kernels, setting, summarize_report
from worker_decode_compare import SAMPLE, TOKEN, word
from worker_gpu_math import Session, execute, generate


def run(gpu_ms, digest="same", side="a", seconds=10.0):
    return dict(side=side, gpu_ms=gpu_ms, compute_ms=gpu_ms + 2, digest=digest, tokens=400, seconds=seconds,
                prefill_s=1.0, capacity=[1, 2])


def row(kernel, gpu, us):
    return dict(kernel=kernel, gpu=gpu, us_per_token=us, launches_per_token=2)


def worker(frames):
    return SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(frames))


TOKEN_FRAME = word(TOKEN) + word(77) + word(2) + b"x"


class ScoringTest(unittest.TestCase):
    def test_it_ranks_kernels_across_shapes_and_cards(self):
        ranked = rank_kernels([row("a", 0, 1000), row("b", 0, 1500), row("a", 1, 1000)])
        self.assertEqual([r["kernel"] for r in ranked], ["a", "b"])
        self.assertEqual((ranked[0]["gpu1_ms"], ranked[0]["launches"]), (1.0, 4))

    def test_it_rejects_an_empty_profile(self):
        with self.assertRaisesRegex(ScoreError, "empty"):
            rank_kernels([])

    def test_it_orders_features_by_target_cost(self):
        ranked = rank_kernels([row("argmax_f32", 0, 10), row("deltanet_step", 1, 900)])
        self.assertEqual(rank_features(ranked, ["argmax", "linear"]), ["linear", "argmax"])

    def test_it_keeps_an_exact_win(self):
        self.assertTrue(judge([run(10), run(10.01)], [run(9.5), run(9.5)])["keep"])

    def test_it_drops_a_win_inside_the_noise(self):
        self.assertFalse(judge([run(10), run(10.4)], [run(10), run(10)])["keep"])

    def test_it_judges_the_output_head_on_compute_time(self):
        faster = dict(run(10), compute_ms=11.8)
        self.assertTrue(judge([run(10), run(10)], [faster, faster], "argmax")["keep"])

    def test_it_drops_changed_output(self):
        verdict = judge([run(10), run(10)], [run(5, "other"), run(5)])
        self.assertEqual((verdict["exact"], verdict["keep"]), (False, False))

    def test_it_summarizes_per_token(self):
        card = dict(gpu_ns={"x": 4_000_000}, groups_ns=dict(launch=10_000_000, gpu_wait=0, select=0),
                    expert_capacity=9)
        summary = summarize_report(dict(tokens=10, sampled_tokens=2, total_ns=200_000_000, cards=[card, card]))
        self.assertEqual((summary["ms"], summary["gpu_ms"], summary["compute_ms"]), (20, 4, 2))

    def test_it_rejects_a_reply_without_samples(self):
        with self.assertRaisesRegex(ScoreError, "no GPU timing"):
            summarize_report(dict(tokens=10, sampled_tokens=0))

    def test_it_compares_sides(self):
        sides = compare_pairs([run(10), run(8, side="b", seconds=8)])
        self.assertEqual((sides["a"]["tok_s"], sides["b"]["tok_s"]), (40, 50))

    def test_it_rejects_pairs_with_different_output(self):
        with self.assertRaisesRegex(ScoreError, "differs"):
            compare_pairs([run(10), run(8, "other", "b")])

    def test_it_reports_cold_prefill_per_build(self):
        sides = compare_builds([dict(run(10), checks=["x"], cold_prefill_s=50.0)])
        self.assertEqual(sides["a"]["cold_prefill_s"], 50.0)

    def test_it_rejects_builds_with_different_checks(self):
        with self.assertRaisesRegex(ScoreError, "checks differ"):
            compare_builds([dict(run(10), checks=["x"]), dict(run(10), checks=["y"])])

    def test_it_rejects_builds_with_different_capacity(self):
        with self.assertRaisesRegex(ScoreError, "capacity"):
            compare_builds([dict(run(10), checks=[]), dict(run(10, side="b"), checks=[], capacity=[3])])

    def test_it_always_starts_from_an_empty_set(self):
        self.assertEqual(setting(["mixer"]), "none,mixer")


class DriverTest(unittest.TestCase):
    def test_it_records_scores_and_cancels_at_the_limit(self):
        scores = struct.pack("<fI", 1.5, 77)
        fake, digest = worker(word(SAMPLE) + scores + TOKEN_FRAME), hashlib.sha256()
        self.assertEqual(generate(fake, 1, 1, digest), 1)
        self.assertEqual(digest.hexdigest(), hashlib.sha256(scores + word(77)).hexdigest())
        self.assertEqual(fake.stdin.getvalue(), word(2) + word(0) + word(0))

    def test_it_counts_the_stopping_token(self):
        self.assertEqual(generate(worker(TOKEN_FRAME + word(0)), 5, 0, hashlib.sha256()), 2)

    def test_it_stacks_only_kept_features(self):
        session, bases = Session(None, [1], "."), []

        def attempt(base, feature, tokens):
            bases.append(base)
            return dict(feature=feature, keep=feature != "slow", runs=[])
        session.attempt = attempt
        with contextlib.redirect_stdout(io.StringIO()):
            chosen = session.select("none", "a,slow,b")
        self.assertEqual((chosen["kept"], bases), (["a", "b"], ["none", "a", "a"]))

    def test_it_rejects_unknown_commands(self):
        session = SimpleNamespace(run=None, profile=None, attempt=None, select=None, pair=None)
        with self.assertRaisesRegex(ValueError, "unknown command"):
            execute(session, "fly")


if __name__ == "__main__":
    unittest.main()
