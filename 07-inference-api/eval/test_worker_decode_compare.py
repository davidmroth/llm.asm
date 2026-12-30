import io
import struct
import unittest
from types import SimpleNamespace

from worker_decode_compare import READY, SAMPLE, TOKEN, compare, generate, paired_rates, word


def worker_for(*frames):
    response = word(2) + word(0) + word(1) + word(2) + word(READY)
    return SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(response + b"".join(frames)))


def selected(token):
    return word(TOKEN) + word(token) + word(2) + b"a"


class WorkerDecodeCompareTest(unittest.TestCase):
    def test_rejects_different_ids_even_when_text_matches(self):
        first = generate(worker_for(selected(7)), "hello", 1, 0)
        second = generate(worker_for(selected(8)), "hello", 1, 0)
        with self.assertRaisesRegex(ValueError, "prompt 0 differs in digest"):
            compare([first], [second])

    def test_rejects_changes_to_sampled_scores(self):
        def sample(score):
            frame = word(SAMPLE) + struct.pack("<fI", score, 9)
            return generate(worker_for(frame, selected(9)), "hello", 1, 1)

        with self.assertRaisesRegex(ValueError, "prompt 0 differs in digest"):
            compare([sample(0.5)], [sample(0.6)])

    def test_truncated_token_is_not_counted(self):
        with self.assertRaisesRegex(EOFError, "0/1 bytes"):
            generate(worker_for(selected(7)[:-1]), "hello", 1, 0)

    def test_time_does_not_affect_parity(self):
        row = generate(worker_for(selected(7)), "hello", 1, 0)
        compare([row], [dict(row, seconds=row["seconds"] + 1)])

    def test_incomplete_trial_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incomplete trial"):
            compare([{}], [])

    def test_paired_rates_exclude_top_k_and_weight_by_elapsed_time(self):
        trials = []
        for worker in ("live", "candidate", "candidate", "live"):
            seconds = 2 if worker == "live" else 1
            rows = [dict(tokens=10, cached=0, digest="same", seconds=seconds * duration)
                    for duration in (1, 2, 3, 100)]
            trials.append(dict(worker=worker, results=rows))
        self.assertEqual(paired_rates(trials), {"live": [2.5, 2.5], "candidate": [5, 5]})

    def test_unbalanced_worker_schedule_is_not_scored(self):
        with self.assertRaisesRegex(ValueError, "reversed worker pairs"):
            paired_rates([dict(worker="live"), dict(worker="candidate")])
