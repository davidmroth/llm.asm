"""Compare one 4,096-token prompt read as one piece and as two halves.

The unsplit pass is the same binary with the half schedule forced off.
Both passes have to return the known first token. Speed is not scored.
"""

from __future__ import annotations

import sys
from pathlib import Path

from resident_score import (
    MATCH_TOKEN,
    PROMPT_TOKENS,
    ResidentLogError,
    ResidentPrefill,
    parse_resident_log,
)


class SplitMatchError(ValueError):
    """A prefill log is missing a scored field."""


def _pass_failures(report: ResidentPrefill, *, parallel: bool) -> list[str]:
    label = "split" if parallel else "unsplit"
    failures: list[str] = []
    if report.prompt_tokens != PROMPT_TOKENS:
        failures.append(f"{label} read {report.prompt_tokens} tokens, want {PROMPT_TOKENS}")
    if report.fill_ms is None or report.cold_token is None:
        failures.append(f"{label} missing cold pass")
    elif report.cold_token != MATCH_TOKEN:
        failures.append(f"{label} cold token {report.cold_token}, want {MATCH_TOKEN}")
    if report.first_token != MATCH_TOKEN:
        failures.append(f"{label} warm token {report.first_token}, want {MATCH_TOKEN}")
    for phase, actual in (("cold", report.cold_parallel), ("warm", report.warm_parallel)):
        if actual != int(parallel):
            failures.append(f"{label} {phase} parallel flag {actual}, want {int(parallel)}")
    return failures


def _check(serial_text: str, split_text: str | None) -> tuple[list[str], list[str]]:
    serial = _load(serial_text, "unsplit")
    summaries = [describe("unsplit", serial)]
    failures = _pass_failures(serial, parallel=False)
    if split_text is not None:
        split = _load(split_text, "split")
        summaries.append(describe("split", split))
        failures.extend(_pass_failures(split, parallel=True))
    return summaries, failures


def match_failures(serial_text: str, split_text: str | None = None) -> list[str]:
    """Validate the control independently before spending GPU time on the split."""
    _, failures = _check(serial_text, split_text)
    return failures


def describe(label: str, report: ResidentPrefill) -> str:
    """One line a person can compare without opening the log."""
    return f"{label}: cold token {report.cold_token}, warm token {report.first_token}"


def _load(text: str, label: str) -> ResidentPrefill:
    try:
        return parse_resident_log(text)
    except ResidentLogError as exc:
        raise SplitMatchError(f"{label} log: {exc}") from exc


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: split_match.py UNSPLIT_LOG SPLIT_LOG | --control UNSPLIT_LOG", file=sys.stderr)
        return 64
    control_only = argv[1] == "--control"
    try:
        serial = Path(argv[2] if control_only else argv[1]).read_text(encoding="utf-8", errors="replace")
        split = None if control_only else Path(argv[2]).read_text(encoding="utf-8", errors="replace")
        summaries, failures = _check(serial, split)
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 2
    except SplitMatchError as exc:
        print(exc, file=sys.stderr)
        return 1
    for summary in summaries:
        print(summary)
    for item in failures:
        print(item, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
