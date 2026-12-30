"""Keep grouped Q4 exact-match as the decode gate.

Grouped checking may count a speed only when every predicted token matches
serial Q4. A mismatch, including the known 4096-token 62/64 result, means
speculative speed does not count. Live-context decode speed is measured
only after that exact match.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

LINE = re.compile(
    r"Expert lookahead mode=(?P<mode>\d+) inputs=(?P<inputs>\d+) "
    r"matches=(?P<matches>\d+) prefix=(?P<prefix>\d+).*?"
    r"tok/s=(?P<tok_s>[0-9.]+)"
    r"(?: mismatch_at=(?P<mismatch_at>\d+) predicted=(?P<predicted>\d+) expected=(?P<expected>\d+))?"
)
SERIAL_MODE = 3
GROUPED_MODES = {4, 5, 6}
LIVE_CONTEXT_MIN = 110_080


@dataclass(frozen=True)
class LookaheadPass:
    mode: int
    inputs: int
    matches: int
    prefix: int
    tok_s: float
    mismatch_at: int | None
    predicted: int | None
    expected: int | None

    @property
    def exact(self) -> bool:
        return self.matches == self.inputs and self.prefix == self.inputs


@dataclass(frozen=True)
class DecodeGate:
    serial_exact: bool
    grouped_exact: bool
    first_mismatch_at: int | None
    predicted: int | None
    expected: int | None
    grouped_tok_s: float | None
    speed_counted: bool
    live_context: bool
    reason: str


def parse_passes(text: str) -> list[LookaheadPass]:
    passes: list[LookaheadPass] = []
    for match in LINE.finditer(text):
        mismatch = match.group("mismatch_at")
        passes.append(
            LookaheadPass(
                mode=int(match.group("mode")),
                inputs=int(match.group("inputs")),
                matches=int(match.group("matches")),
                prefix=int(match.group("prefix")),
                tok_s=float(match.group("tok_s")),
                mismatch_at=int(mismatch) if mismatch is not None else None,
                predicted=int(match.group("predicted")) if match.group("predicted") else None,
                expected=int(match.group("expected")) if match.group("expected") else None,
            )
        )
    if not passes:
        raise ValueError("no Expert lookahead rows in the log")
    return passes


def score_passes(passes: list[LookaheadPass], context_tokens: int) -> DecodeGate:
    serial = [row for row in passes if row.mode == SERIAL_MODE]
    grouped = [row for row in passes if row.mode in GROUPED_MODES]
    if not serial:
        raise ValueError("grouped decode gate needs a serial mode 3 control")
    if not grouped:
        raise ValueError("grouped decode gate needs grouped modes 4, 5, or 6")
    serial_exact = all(row.exact for row in serial)
    grouped_exact = all(row.exact for row in grouped)
    first_miss = next((row for row in grouped if not row.exact), None)
    live_context = context_tokens >= LIVE_CONTEXT_MIN
    speed_counted = serial_exact and grouped_exact and live_context
    grouped_tok_s = grouped[-1].tok_s if grouped_exact else None
    if not serial_exact:
        reason = "serial Q4 control did not match the recorded continuation"
    elif not grouped_exact:
        reason = (
            f"grouped Q4 mismatch at input {first_miss.mismatch_at}: "
            f"predicted {first_miss.predicted} expected {first_miss.expected}; "
            "speculative speed does not count"
        )
    elif not live_context:
        reason = (
            f"grouped Q4 matched serial decode, but context {context_tokens} "
            f"is below the live {LIVE_CONTEXT_MIN}-token shape"
        )
    else:
        reason = f"grouped Q4 matched serial decode at live context; {grouped_tok_s:.2f} tok/s counts"
    return DecodeGate(
        serial_exact=serial_exact,
        grouped_exact=grouped_exact,
        first_mismatch_at=None if first_miss is None else first_miss.mismatch_at,
        predicted=None if first_miss is None else first_miss.predicted,
        expected=None if first_miss is None else first_miss.expected,
        grouped_tok_s=grouped_tok_s,
        speed_counted=speed_counted,
        live_context=live_context,
        reason=reason,
    )


def score_log(text: str, context_tokens: int) -> DecodeGate:
    return score_passes(parse_passes(text), context_tokens)


def describe(gate: DecodeGate) -> str:
    counted = "counted" if gate.speed_counted else "not counted"
    return f"grouped decode gate: {gate.reason}; speed {counted}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-log", required=True)
    parser.add_argument("--context", type=int, default=4096)
    options = parser.parse_args(argv)
    gate = score_log(Path(options.check_log).read_text(encoding="utf-8"), options.context)
    print(describe(gate))
    return 0 if gate.grouped_exact and gate.serial_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
