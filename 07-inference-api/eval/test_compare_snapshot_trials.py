import unittest

from compare_snapshot_trials import compare_trials
from gpu_math_scores import ScoreError


def row(case, seconds, cached=0, output=7, digest="same"):
    return dict(case=case, length=10001, cached=cached, seconds=seconds, output=[output],
                snapshot_depth=9984, snapshot_sha256=digest)


def trial(cold=10.0, followup=2.0, restored=2.0, **changes):
    return [row("cold", cold), row("followup-1", followup, 9000, **changes), row("restored", restored, 9000)]


class CompareSnapshotTrials(unittest.TestCase):
    def test_it_passes_a_faster_identical_build(self):
        report = compare_trials([trial()], [trial(cold=8.0)])
        self.assertTrue(report["passed"])
        self.assertEqual(report["phases"]["cold"]["candidate_tok_s"], 1250.0)
        self.assertEqual(report["phases"]["followup"]["reference_tok_s"], 500.0)

    def test_it_fails_a_build_without_a_faster_cold_prompt(self):
        self.assertFalse(compare_trials([trial()], [trial()])["passed"])

    def test_it_fails_slower_follow_ups(self):
        report = compare_trials([trial()], [trial(cold=8.0, followup=2.5)])
        self.assertTrue(report["phases"]["followup"]["slower"])
        self.assertFalse(report["passed"])

    def test_it_tolerates_variation_seen_in_the_reference(self):
        report = compare_trials([trial(followup=1.8), trial(followup=2.2)], [trial(cold=8.0, followup=2.3)])
        self.assertTrue(report["passed"])

    def test_it_rejects_changed_output(self):
        with self.assertRaisesRegex(ScoreError, "differs"):
            compare_trials([trial()], [trial(output=8)])

    def test_it_rejects_a_changed_checkpoint(self):
        with self.assertRaisesRegex(ScoreError, "differs"):
            compare_trials([trial()], [trial(digest="other")])

    def test_it_rejects_a_missing_checkpoint(self):
        with self.assertRaisesRegex(ScoreError, "followup-1 lacks"):
            compare_trials([trial()], [trial(digest=None)])

    def test_it_rejects_an_unfinished_trial(self):
        with self.assertRaisesRegex(ScoreError, "through a restore"):
            compare_trials([trial()], [trial()[:2]])

    def test_it_rejects_a_missing_side(self):
        with self.assertRaisesRegex(ScoreError, "at least one trial"):
            compare_trials([trial()], [])


if __name__ == "__main__":
    unittest.main()
