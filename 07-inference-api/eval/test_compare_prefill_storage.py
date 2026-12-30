import unittest

from compare_prefill_storage import compare_storage


def trial():
    return [
        dict(length=length, cached=cached, output=[404, 248046], seconds=seconds,
             uploads=120, faults=1, staging_ns=500_000_000, drive_ns=20_000_000,
             model_resident_before=50 << 30, prefill_read_bytes=64 << 20)
        for length, cached, seconds in (
            (65536, 0, 75), (66304, 65280, 2), (67072, 66048, 4), (67840, 66816, 6)
        )
    ]


class StorageComparisonTest(unittest.TestCase):
    def test_prompt_time_cannot_hide_a_follow_up_regression(self):
        candidate = trial()
        candidate[0]["seconds"] = 60
        candidate[2]["seconds"] = 7
        report = compare_storage(trial(), candidate)
        self.assertAlmostEqual(report["prompt"]["time_change_pct"], -20)
        self.assertEqual(report["cached"]["time_change_pct"], 25)
        self.assertEqual(report["cached"]["candidate"]["tok_s"], 3 * 1023 / 15)

    def test_reports_cache_warmth_per_request_and_only_sums_follow_up_reads(self):
        candidate = trial()
        candidate[1]["model_resident_before"] = 52 << 30
        cached = compare_storage(trial(), candidate)["cached"]["candidate"]
        self.assertEqual(cached["resident_gib_before"], [52, 50, 50])
        self.assertEqual(cached["read_mib"], 192)
        self.assertEqual(cached["staging_cpu_s"], 1.5)
        self.assertEqual(cached["fault_wait_s"], 0.06)

    def test_rejects_even_matching_truncated_runs(self):
        with self.assertRaisesRegex(ValueError, "3 follow-ups"):
            compare_storage(trial()[:-1], trial()[:-1])

    def test_rejects_a_different_stop_token(self):
        candidate = trial()
        candidate[2]["output"][-1] = 248045
        with self.assertRaisesRegex(ValueError, "request 2: continuation differs"):
            compare_storage(trial(), candidate)

    def test_rejects_invalid_measurements_before_scoring(self):
        for field, value, message in (
            ("cached", 0, "expected length/cache (66304, 65280)"),
            ("output", [], "missing continuation"),
            ("seconds", float("nan"), "invalid prefill time"),
            ("prefill_read_bytes", None, "invalid prefill_read_bytes"),
        ):
            with self.subTest(field=field):
                candidate = trial()
                candidate[1][field] = value
                with self.assertRaises(ValueError) as error:
                    compare_storage(trial(), candidate)
                self.assertEqual(str(error.exception), f"request 1: {message}")
