import unittest

from record_prefill_baseline import compare_captures, tokens_only
from worker_prefill_exact_compare import ExactMismatch


def capture(output, digest="abc"):
    return {
        "prefill": [{"length": 4096, "cached": 0, "output": output, "tok_s": 1.0}],
        "decode": [{"cached": 0, "tokens": 32, "digest": digest, "seconds": 1.0}],
    }


class RecordPrefillBaselineTest(unittest.TestCase):
    def test_matching_captures_pass(self):
        compare_captures(capture([1, 2, 3]), capture([1, 2, 3]))

    def test_repeat_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ExactMismatch, "continuation differs"):
            compare_captures(capture([1, 2, 3]), capture([1, 2, 4]))

    def test_tokens_only_drops_timing_fields(self):
        recorded = tokens_only(capture([7, 8]))
        self.assertEqual(recorded["prefill"][0]["output"], [7, 8])
        self.assertNotIn("tok_s", recorded["prefill"][0])
        self.assertEqual(recorded["decode"][0]["digest"], "abc")


if __name__ == "__main__":
    unittest.main()
