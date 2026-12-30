import io
import unittest
from unittest.mock import patch

from prefill_storage import PrefillStorage, read_bytes, resident_bytes


class StorageTest(unittest.TestCase):
    @patch("prefill_storage.subprocess.check_output",
           return_value=b'{"fincore":[{"res":4096,"size":8192}]}')
    @patch("prefill_storage.Path.open")
    def test_only_counts_physical_reads_between_grants_and_ready(self, counters, fincore):
        counters.side_effect = [io.StringIO(f"rchar: 99999\nread_bytes: {value}\n")
                                for value in (1024, 5120)]
        probe = PrefillStorage(42, "weights")
        probe.begin()
        self.assertEqual(probe.finish(), {"model_resident_before": 4096, "prefill_read_bytes": 4096})
        fincore.assert_called_once()

    @patch("prefill_storage.Path.open", return_value=io.StringIO("rchar: 12\n"))
    def test_missing_physical_counter_is_not_zero_reads(self, _):
        with self.assertRaisesRegex(ValueError, "no read_bytes counter for worker 7"):
            read_bytes(7)

    @patch("prefill_storage.subprocess.check_output",
           return_value=b'{"fincore":[{"res":8192,"size":4096}]}')
    def test_rejects_impossible_residency(self, _):
        with self.assertRaisesRegex(ValueError, "invalid model residency"):
            resident_bytes("weights")

    @patch("prefill_storage.subprocess.check_output",
           return_value=b'{"fincore":[{"res":0,"size":4096}]}')
    @patch("prefill_storage.Path.open")
    def test_rejects_read_counter_reset(self, counters, _):
        counters.side_effect = [io.StringIO(f"read_bytes: {value}\n") for value in (512, 0)]
        probe = PrefillStorage(7, "weights")
        probe.begin()
        with self.assertRaisesRegex(ValueError, "worker 7 read counter decreased"):
            probe.finish()
