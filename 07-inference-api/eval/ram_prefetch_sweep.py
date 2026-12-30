"""Score a decode RAM-prefetch sweep against serial Q4 token IDs.

Each run restores a live-shaped prefix, writes the same number of tokens,
and records real SSD reads separately from minor faults. A candidate wins
only when every generated ID matches the baseline and decode drive wait
or physical reads go down.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

LEAVE_BYTES = 8 << 30
DEFAULT_KNOBS = {
    "decay": 64,
    "cap": 64,
    "lookahead": 1,
    "heat": 1,
}
SWEEP = {
    "decay": (32, 64, 128, 256),
    "cap": (8, 16, 32, 64),
    "lookahead": (1, 2, 4),
    "heat": (1, 2, 4),
}

_FIRST = re.compile(r"^First token:\s+(\d+)\s*$", re.MULTILINE)
_DECODE = re.compile(
    r"^Decode speed:\s+([0-9]+(?:\.[0-9]+)?)\s+tok/s\s+\(([0-9]+(?:\.[0-9]+)?)\s+ms/tok,\s+(\d+)\s+tokens\)\s*$",
    re.MULTILINE,
)
_WRITE = re.compile(
    r"^Write GPU ([01]) ns:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$",
    re.MULTILINE,
)
_IDS = re.compile(r"^Generated token IDs:\s+([0-9 ]+)\s*$", re.MULTILINE)
_RAM = re.compile(
    r"^Decode RAM prefetch:\s+(\d+)\s+prefill=(\d+)\s+hits=(\d+)\s+wasted=(\d+)\s*$",
    re.MULTILINE,
)


class SweepError(ValueError):
    """A sweep log is missing a required field or broke an invariant."""


@dataclass(frozen=True)
class SweepRun:
    label: str
    decay: int
    cap: int
    lookahead: int
    heat: int
    first_token: int
    decode_tok_s: float
    tokens: int
    generated_ids: tuple[int, ...]
    drive_wait_ns: int
    decode_read_bytes: int
    decode_major_faults: int
    decode_minor_faults: int
    mem_available_bytes: int
    prefetch_issued: int
    prefetch_hits: int
    prefetch_wasted: int


def parse_generated_ids(text: str) -> tuple[int, ...]:
    match = _IDS.search(text)
    if not match:
        raise SweepError("generated token IDs are missing")
    ids = tuple(int(part) for part in match.group(1).split())
    if not ids:
        raise SweepError("generated token IDs are empty")
    return ids


def parse_cli_log(text: str) -> dict[str, object]:
    first = _FIRST.search(text)
    decode = _DECODE.search(text)
    writes = _WRITE.findall(text)
    ram = _RAM.search(text)
    if not first or not decode:
        raise SweepError("CLI log is missing first token or decode speed")
    if len(writes) != 2:
        raise SweepError("CLI log is missing both GPU write-stage lines")
    drive_wait_ns = int(writes[0][1]) + int(writes[1][1])
    issued = hits = wasted = 0
    if ram:
        issued, _, hits, wasted = (int(ram.group(i)) for i in range(1, 5))
    return {
        "first_token": int(first.group(1)),
        "decode_tok_s": float(decode.group(1)),
        "tokens": int(decode.group(3)),
        "generated_ids": parse_generated_ids(text),
        "drive_wait_ns": drive_wait_ns,
        "prefetch_issued": issued,
        "prefetch_hits": hits,
        "prefetch_wasted": wasted,
    }


def ids_match(baseline: Iterable[int], candidate: Iterable[int]) -> bool:
    return tuple(baseline) == tuple(candidate)


def keeps_ram_reserve(mem_available_bytes: int, leave_bytes: int = LEAVE_BYTES) -> bool:
    return mem_available_bytes >= leave_bytes


def candidate_beats_baseline(baseline: SweepRun, candidate: SweepRun) -> bool:
    if not ids_match(baseline.generated_ids, candidate.generated_ids):
        return False
    if not keeps_ram_reserve(candidate.mem_available_bytes):
        return False
    fewer_reads = candidate.decode_read_bytes < baseline.decode_read_bytes
    less_drive = candidate.drive_wait_ns < baseline.drive_wait_ns
    return fewer_reads or less_drive


def choose_winner(runs: list[SweepRun]) -> SweepRun:
    if not runs:
        raise SweepError("sweep produced no runs")
    baseline = next((run for run in runs if run.label == "baseline"), runs[0])
    winners = [run for run in runs if candidate_beats_baseline(baseline, run)]
    if not winners:
        return baseline
    return min(winners, key=lambda run: (run.decode_read_bytes, run.drive_wait_ns, -run.decode_tok_s))


def ofat_cases() -> list[dict[str, int | str]]:
    cases: list[dict[str, int | str]] = [{"label": "baseline", **DEFAULT_KNOBS}]
    for name, values in SWEEP.items():
        for value in values:
            if value == DEFAULT_KNOBS[name]:
                continue
            knobs = dict(DEFAULT_KNOBS)
            knobs[name] = value
            cases.append({"label": f"{name}-{value}", **knobs})
    return cases


def env_for(knobs: dict[str, int]) -> dict[str, str]:
    return {
        "ASM_RAM_DECAY_INTERVAL": str(knobs["decay"]),
        "ASM_RAM_PREFETCH_CAP": str(knobs["cap"]),
        "ASM_RAM_LOOKAHEAD": str(knobs["lookahead"]),
        "ASM_RAM_HEAT_MIN": str(knobs["heat"]),
    }


def load_run(path: Path) -> SweepRun:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["generated_ids"] = tuple(payload["generated_ids"])
    return SweepRun(**payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", action="store_true")
    parser.add_argument("--score-dir", type=Path)
    options = parser.parse_args(argv)
    if options.cases:
        print(json.dumps(ofat_cases()))
        return 0
    if not options.score_dir:
        raise SweepError("pass --cases or --score-dir")
    runs = [
        load_run(path)
        for path in sorted(options.score_dir.glob("*.json"))
        if "generated_ids" in json.loads(path.read_text(encoding="utf-8"))
    ]
    winner = choose_winner(runs)
    print(json.dumps({"winner": asdict(winner), "runs": [asdict(run) for run in runs]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
