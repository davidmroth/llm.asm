"""Time the 4,096-token prompt as one piece, then as two halves.

Correctness is the same gate as the split match: both passes must return
the known first token, and the split pass must actually run in parallel.
A new speed record counts only when the split warm pass is also faster
than the trusted 1,035.61 tok/s reading.
"""

from __future__ import annotations

import sys
from pathlib import Path

from resident_score import ResidentLogError, ResidentPrefill, parse_resident_log
from split_match import SplitMatchError, match_failures

BASELINE_TOK_S = 1035.61


class SplitTimingError(ValueError):
    """A timing log is missing a scored field."""


def describe(label: str, report: ResidentPrefill) -> str:
    """One line with the cold fill, warm speed, token, and specialist copies."""
    fill = "absent" if report.fill_ms is None else f"{report.fill_ms} ms"
    return (
        f"{label}: fill {fill}; warm {report.prefill_tok_s:.2f} tok/s; "
        f"cold token {report.cold_token}; warm token {report.first_token}; "
        f"{report.copies} copies"
    )


def record_failures(serial: ResidentPrefill, split: ResidentPrefill) -> list[str]:
    """Reasons this pair is not a new comparable speed record."""
    failures: list[str] = []
    if split.prefill_tok_s <= BASELINE_TOK_S:
        failures.append(
            f"split warm {split.prefill_tok_s:.2f} tok/s is not above {BASELINE_TOK_S:.2f}"
        )
    if serial.prefill_tok_s <= 0 or split.prefill_tok_s <= 0:
        failures.append("warm prefill speed is missing")
    return failures


def score_logs(serial_text: str, split_text: str | None) -> tuple[list[str], list[str]]:
    """Return printable summaries and every reason the pair fails."""
    serial = _load(serial_text, "unsplit")
    summaries = [describe("unsplit", serial)]
    if split_text is None:
        return summaries, match_failures(serial_text)
    split = _load(split_text, "split")
    summaries.append(describe("split", split))
    failures = match_failures(serial_text, split_text)
    if not failures:
        failures.extend(record_failures(serial, split))
    return summaries, failures


def _load(text: str, label: str) -> ResidentPrefill:
    try:
        return parse_resident_log(text)
    except ResidentLogError as exc:
        raise SplitTimingError(f"{label} log: {exc}") from exc


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(
            "usage: split_timing.py UNSPLIT_LOG SPLIT_LOG | --control UNSPLIT_LOG",
            file=sys.stderr,
        )
        return 64
    control_only = argv[1] == "--control"
    try:
        serial = Path(argv[2] if control_only else argv[1]).read_text(
            encoding="utf-8", errors="replace"
        )
        split = None if control_only else Path(argv[2]).read_text(
            encoding="utf-8", errors="replace"
        )
        summaries, failures = score_logs(serial, split)
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 2
    except (SplitTimingError, SplitMatchError) as exc:
        print(exc, file=sys.stderr)
        return 1
    for summary in summaries:
        print(summary)
    for item in failures:
        print(item, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
