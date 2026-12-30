"""Score the dual-GPU 4,096-token prefill check for the scorecard.

Each serial and split log must return token 248046 on the cold and warm
passes, keep the expected card schedule, and stay above the resident
speed and hit floors. A missing log fails the rows that depend on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from resident_score import (
    MATCH_TOKEN,
    MIN_PREFILL_TOK_S,
    MIN_SCORED_HIT_PERCENT,
    ResidentLogError,
    ResidentPrefill,
    gate_failures,
    parse_resident_log,
)
from split_match import SplitMatchError, match_failures

SERIAL_TOKEN = "gpu-serial-token"
SERIAL_SPEED = "gpu-serial-speed"
SPLIT_TOKEN = "gpu-split-token"
SPLIT_SPEED = "gpu-split-speed"
TEST_IDS = (SERIAL_TOKEN, SERIAL_SPEED, SPLIT_TOKEN, SPLIT_SPEED)


@dataclass(frozen=True)
class GpuCheckResult:
    """One named scorecard row from the GPU prefill check."""

    test_id: str
    passed: bool
    reason: str
    details: dict[str, object]


def score_logs(serial_text: str | None, split_text: str | None) -> list[GpuCheckResult]:
    """Score the serial and split logs into the four official GPU rows."""
    serial = _parse(serial_text, "serial")
    split = _parse(split_text, "split")
    match = _match_failures(serial_text, split_text)
    return [
        _token_row(SERIAL_TOKEN, serial, match, parallel=False),
        _speed_row(SERIAL_SPEED, serial),
        _token_row(SPLIT_TOKEN, split, match, parallel=True),
        _speed_row(SPLIT_SPEED, split),
    ]


def _parse(text: str | None, label: str) -> ResidentPrefill | str:
    if text is None:
        return f"{label} log is missing"
    try:
        return parse_resident_log(text)
    except ResidentLogError as exc:
        return f"{label} log: {exc}"


def _match_failures(serial_text: str | None, split_text: str | None) -> list[str]:
    if serial_text is None:
        return ["serial log is missing"]
    try:
        return match_failures(serial_text, split_text)
    except SplitMatchError as exc:
        return [str(exc)]


def _token_row(
    test_id: str,
    report: ResidentPrefill | str,
    match: list[str],
    *,
    parallel: bool,
) -> GpuCheckResult:
    if isinstance(report, str):
        return GpuCheckResult(test_id, False, report, {})
    failures = [
        item
        for item in match
        if _belongs_to_schedule(item, parallel)
        and ("token" in item or "parallel" in item or "missing" in item or "log:" in item)
    ]
    if report.cold_token != MATCH_TOKEN:
        failures.append(f"cold token {report.cold_token}, want {MATCH_TOKEN}")
    if report.first_token != MATCH_TOKEN:
        failures.append(f"warm token {report.first_token}, want {MATCH_TOKEN}")
    expected = int(parallel)
    if report.cold_parallel != expected or report.warm_parallel != expected:
        schedule = "split" if parallel else "serial"
        failures.append(f"{schedule} schedule flags were not {expected} on both passes")
    details = {
        "cold_token": report.cold_token,
        "warm_token": report.first_token,
        "cold_parallel": report.cold_parallel,
        "warm_parallel": report.warm_parallel,
    }
    if failures:
        return GpuCheckResult(test_id, False, "; ".join(dict.fromkeys(failures)), details)
    return GpuCheckResult(test_id, True, "passed", details)


def _speed_row(test_id: str, report: ResidentPrefill | str) -> GpuCheckResult:
    if isinstance(report, str):
        return GpuCheckResult(test_id, False, report, {})
    failures = [
        item
        for item in gate_failures(report)
        if "tok/s" in item or "hit rate" in item or "fill" in item or "prompt" in item
    ]
    details = {
        "prefill_tok_s": report.prefill_tok_s,
        "hit_percent": report.hit_percent,
        "fill_ms": report.fill_ms,
        "min_tok_s": MIN_PREFILL_TOK_S,
        "min_hit_percent": MIN_SCORED_HIT_PERCENT,
    }
    if failures:
        return GpuCheckResult(test_id, False, "; ".join(failures), details)
    reason = f"{report.prefill_tok_s:.2f} tok/s, hits {report.hit_percent:.2f}%"
    return GpuCheckResult(test_id, True, reason, details)


def _belongs_to_schedule(item: str, parallel: bool) -> bool:
    if parallel:
        return item.startswith("split")
    return item.startswith("unsplit") or item.startswith("serial")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    serial_text = _read(args.serial)
    split_text = _read(args.split)
    results = score_logs(serial_text, split_text)
    if args.json:
        print(json.dumps([asdict(row) for row in results]))
    else:
        for row in results:
            status = "passed" if row.passed else "failed"
            print(f"{row.test_id}: {status}: {row.reason}")
    return 0 if all(row.passed for row in results) else 1


def _read(path: Path | None) -> str | None:
    if path is None:
        return None
    return path.read_text(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    raise SystemExit(main())
