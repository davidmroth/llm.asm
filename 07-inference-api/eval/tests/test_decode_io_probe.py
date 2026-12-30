"""Decode I/O probe keeps SSD reads separate from minor faults."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decode_io_probe import DecodeIoError, DecodeIoProbe, prefetch_precision, read_process_io


STAT_TEMPLATE = (
    "42 (flash-next) S 1 1 1 0 0 0 {minor} 0 {major} 0 0 0 0 0 0 0 0 0 0 0 0\n"
)


def write_proc(root: Path, pid: int, read_bytes: int, major: int, minor: int, available_kib: int) -> None:
    proc = root / str(pid)
    proc.mkdir(parents=True, exist_ok=True)
    (proc / "io").write_text(f"rchar: 99\nread_bytes: {read_bytes}\n", encoding="utf-8")
    (proc / "stat").write_text(
        STAT_TEMPLATE.format(minor=minor, major=major),
        encoding="utf-8",
    )
    (root / "meminfo").write_text(
        f"MemTotal:       65000000 kB\nMemAvailable:   {available_kib} kB\n",
        encoding="utf-8",
    )


class DecodeIoProbeTests(unittest.TestCase):
    def test_decode_probe_counts_physical_reads_separately_from_minor_faults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_proc(root, 7, 1000, 2, 10, 8000)
            probe = DecodeIoProbe(7, root)
            probe.begin_prefill()
            write_proc(root, 7, 5000, 4, 40, 7000)
            probe.end_prefill()
            probe.begin_decode()
            write_proc(root, 7, 5600, 5, 90, 6500)
            decode = probe.end_decode()
            self.assertEqual(decode.read_bytes, 600)
            self.assertEqual(decode.major_faults, 1)
            self.assertEqual(decode.minor_faults, 50)
            report = probe.report(hits=3, issued=4)
            self.assertEqual(report["prefill_read_bytes"], 4000)
            self.assertEqual(report["decode_read_bytes"], 600)
            self.assertEqual(report["prefetch_precision"], 0.75)

    def test_decode_probe_can_finish_from_the_last_live_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_proc(root, 7, 5000, 2, 10, 8000)
            probe = DecodeIoProbe(7, root)
            probe.begin_decode()
            write_proc(root, 7, 5600, 5, 90, 6500)
            last = read_process_io(7, root)
            decode = probe.end_decode_from(last)
            self.assertEqual(decode.read_bytes, 600)
            self.assertEqual(decode.major_faults, 3)

    def test_decode_probe_rejects_a_decreasing_read_counter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_proc(root, 7, 5000, 2, 10, 8000)
            probe = DecodeIoProbe(7, root)
            probe.begin_decode()
            write_proc(root, 7, 1000, 2, 10, 8000)
            with self.assertRaisesRegex(DecodeIoError, "read_bytes counter decreased"):
                probe.end_decode()

    def test_prefetch_precision_is_hits_divided_by_issued(self) -> None:
        self.assertEqual(prefetch_precision(3, 4), 0.75)
        self.assertIsNone(prefetch_precision(0, 0))
        with self.assertRaisesRegex(DecodeIoError, "hits cannot exceed"):
            prefetch_precision(5, 4)
