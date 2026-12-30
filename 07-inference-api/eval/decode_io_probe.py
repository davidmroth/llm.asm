"""Decode-only storage probe for the Q4 worker.

Physical SSD reads come from /proc/<pid>/io read_bytes. Major faults come
from /proc/<pid>/stat. Minor faults are recorded separately and never
treated as drive traffic. Prefill and decode snapshots stay in different
fields so a follow-up cannot hide decode wait inside prompt reading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class DecodeIoError(ValueError):
    """A required Linux counter is missing or moved backwards."""


@dataclass(frozen=True)
class ProcessIo:
    read_bytes: int
    major_faults: int
    minor_faults: int
    mem_available_bytes: int


@dataclass(frozen=True)
class PhaseDelta:
    read_bytes: int
    major_faults: int
    minor_faults: int
    mem_available_bytes: int


def parse_read_bytes(text: str, pid: int) -> int:
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name == "read_bytes":
            return int(value.strip())
    raise DecodeIoError(f"no read_bytes counter for worker {pid}")


def parse_stat_faults(text: str, pid: int) -> tuple[int, int]:
    close = text.rfind(")")
    if close < 0:
        raise DecodeIoError(f"no fault counters for worker {pid}")
    fields = text[close + 2 :].split()
    if len(fields) < 10:
        raise DecodeIoError(f"short stat line for worker {pid}")
    minor_faults = int(fields[7])
    major_faults = int(fields[9])
    return major_faults, minor_faults


def parse_mem_available(text: str) -> int:
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            return int(parts[1]) * 1024
    raise DecodeIoError("MemAvailable is missing")


def read_process_io(
    pid: int,
    proc_root: Path = Path("/proc"),
) -> ProcessIo:
    io_text = (proc_root / str(pid) / "io").read_text(encoding="utf-8")
    stat_text = (proc_root / str(pid) / "stat").read_text(encoding="utf-8")
    mem_text = (proc_root / "meminfo").read_text(encoding="utf-8")
    major_faults, minor_faults = parse_stat_faults(stat_text, pid)
    return ProcessIo(
        read_bytes=parse_read_bytes(io_text, pid),
        major_faults=major_faults,
        minor_faults=minor_faults,
        mem_available_bytes=parse_mem_available(mem_text),
    )


def delta(before: ProcessIo, after: ProcessIo) -> PhaseDelta:
    if after.read_bytes < before.read_bytes:
        raise DecodeIoError("read_bytes counter decreased")
    if after.major_faults < before.major_faults:
        raise DecodeIoError("major fault counter decreased")
    if after.minor_faults < before.minor_faults:
        raise DecodeIoError("minor fault counter decreased")
    return PhaseDelta(
        read_bytes=after.read_bytes - before.read_bytes,
        major_faults=after.major_faults - before.major_faults,
        minor_faults=after.minor_faults - before.minor_faults,
        mem_available_bytes=after.mem_available_bytes,
    )


def prefetch_precision(hits: int, issued: int) -> float | None:
    if issued < 0 or hits < 0:
        raise DecodeIoError("prefetch counters cannot be negative")
    if hits > issued:
        raise DecodeIoError("prefetch hits cannot exceed issued reads")
    if issued == 0:
        return None
    return hits / issued


class DecodeIoProbe:
    """Capture prefill and decode storage deltas as two separate phases."""

    def __init__(self, pid: int, proc_root: Path = Path("/proc")) -> None:
        self.pid = pid
        self.proc_root = proc_root
        self._mark: ProcessIo | None = None
        self.prefill: PhaseDelta | None = None
        self.decode: PhaseDelta | None = None

    def begin_prefill(self) -> None:
        self._mark = read_process_io(self.pid, self.proc_root)

    def end_prefill(self) -> PhaseDelta:
        self.prefill = self._finish_phase()
        return self.prefill

    def begin_decode(self) -> None:
        self._mark = read_process_io(self.pid, self.proc_root)

    def end_decode(self) -> PhaseDelta:
        self.decode = self._finish_phase()
        return self.decode

    def end_decode_from(self, after: ProcessIo) -> PhaseDelta:
        if self._mark is None:
            raise DecodeIoError("phase snapshot was not started")
        self.decode = delta(self._mark, after)
        self._mark = None
        return self.decode

    def report(self, hits: int, issued: int) -> dict[str, float | int | None]:
        if self.prefill is None or self.decode is None:
            raise DecodeIoError("prefill and decode snapshots are both required")
        return {
            "prefill_read_bytes": self.prefill.read_bytes,
            "prefill_major_faults": self.prefill.major_faults,
            "prefill_minor_faults": self.prefill.minor_faults,
            "decode_read_bytes": self.decode.read_bytes,
            "decode_major_faults": self.decode.major_faults,
            "decode_minor_faults": self.decode.minor_faults,
            "decode_mem_available_bytes": self.decode.mem_available_bytes,
            "prefetch_hits": hits,
            "prefetch_issued": issued,
            "prefetch_precision": prefetch_precision(hits, issued),
        }

    def _finish_phase(self) -> PhaseDelta:
        if self._mark is None:
            raise DecodeIoError("phase snapshot was not started")
        finished = delta(self._mark, read_process_io(self.pid, self.proc_root))
        self._mark = None
        return finished
