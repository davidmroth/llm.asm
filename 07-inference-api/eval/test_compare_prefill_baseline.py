import unittest

from compare_prefill_baseline import compare_saved
from worker_prefill_exact_compare import ExactMismatch


def tokens(output, digest="abc"):
    return {
        "prefill": [{"length": 4096, "cached": 0, "output": output}],
        "decode": [{"cached": 0, "tokens": 32, "digest": digest}],
    }


class ComparePrefillBaselineTest(unittest.TestCase):
    def test_matching_saved_tokens_pass(self):
        compare_saved(tokens([1, 2, 3]), tokens([1, 2, 3]))

    def test_changed_continuation_is_rejected(self):
        with self.assertRaisesRegex(ExactMismatch, "continuation differs"):
            compare_saved(tokens([1, 2, 3]), tokens([1, 2, 4]))

    def test_changed_decode_digest_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "differs in digest"):
            compare_saved(tokens([1, 2, 3], "abc"), tokens([1, 2, 3], "xyz"))


if __name__ == "__main__":
    unittest.main()
