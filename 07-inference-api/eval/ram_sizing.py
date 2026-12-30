"""Read-only host RAM sizing for the Flash Next Q4 working set.

Software prefetch cannot keep a ~68 GB expert slab in ~62 GiB of RAM.
This module turns measured footprints into a 96 GiB or 128 GiB
recommendation without changing production.
"""

from __future__ import annotations

from dataclasses import dataclass

RESERVE_BYTES = 8 << 30
BOARD_MAX_BYTES = 96 << 30
UPGRADE_96_BYTES = 96 << 30


class RamSizingError(ValueError):
    """A required sizing field is missing or impossible."""


@dataclass(frozen=True)
class RamSnapshot:
    mem_total_bytes: int
    mem_available_bytes: int
    expert_slab_bytes: int
    ple_bytes: int
    ple_resident_bytes: int
    model_resident_bytes: int
    worker_rss_bytes: int
    api_rss_bytes: int
    dimm_slots: int | None
    dimm_populated: int | None
    max_capacity_bytes: int | None


@dataclass(frozen=True)
class RamRecommendation:
    working_set_bytes: int
    fits_current: bool
    recommended_bytes: int | None
    reason: str


def parse_meminfo_kib(text: str, key: str) -> int:
    prefix = f"{key}:"
    for line in text.splitlines():
        if line.startswith(prefix):
            return int(line.split()[1]) * 1024
    raise RamSizingError(f"{key} is missing")


def working_set_bytes(snapshot: RamSnapshot) -> int:
    if snapshot.expert_slab_bytes <= 0:
        raise RamSizingError("expert slab size is missing")
    hot_ple = min(snapshot.ple_resident_bytes, snapshot.ple_bytes)
    # Worker RSS already includes mapped model pages that fincore also counts.
    worker_overhead = max(0, snapshot.worker_rss_bytes - snapshot.model_resident_bytes)
    return (
        snapshot.expert_slab_bytes
        + hot_ple
        + worker_overhead
        + snapshot.api_rss_bytes
        + RESERVE_BYTES
    )


def recommend(snapshot: RamSnapshot) -> RamRecommendation:
    needed = working_set_bytes(snapshot)
    if needed <= snapshot.mem_total_bytes:
        return RamRecommendation(
            working_set_bytes=needed,
            fits_current=True,
            recommended_bytes=None,
            reason="current RAM already holds the measured Q4 working set",
        )
    board_max = snapshot.max_capacity_bytes or BOARD_MAX_BYTES
    if needed <= UPGRADE_96_BYTES and UPGRADE_96_BYTES <= board_max:
        return RamRecommendation(
            working_set_bytes=needed,
            fits_current=False,
            recommended_bytes=UPGRADE_96_BYTES,
            reason="upgrade so the Q4 expert slab, hot PLE pages, and 8 GiB reserve fit",
        )
    return RamRecommendation(
        working_set_bytes=needed,
        fits_current=False,
        recommended_bytes=None,
        reason="this board tops out at 96 GiB, which still cannot hold the measured working set",
    )
