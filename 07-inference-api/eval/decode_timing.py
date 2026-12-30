"""Score a decode timing log from flash-next-gpu.

The CLI prefills the known 4,096-token prompt, then writes a fixed number
of tokens. Token 248046 is end of reply, so the timing pass keeps writing
after that token. A run counts only when the first token is 248046 and both
cards report the write stages. The stage lines name the wait; they are
activity, not elapsed time, because the other card's turn is counted as
card wait.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

MATCH_TOKEN = 248046
MIN_DECODE_TOKENS = 32
STAGE_NAMES = (
    "drive wait",
    "memory copy",
    "copy to GPU",
    "specialist math",
    "card wait",
)

_TOKEN = re.compile(r"^First token:\s+(\d+)\s*$", re.MULTILINE)
_DECODE = re.compile(
    r"^Decode speed:\s+([0-9]+(?:\.[0-9]+)?)\s+tok/s\s+\(([0-9]+(?:\.[0-9]+)?)\s+ms/tok,\s+(\d+)\s+tokens\)\s*$",
    re.MULTILINE,
)
_WRITE = re.compile(
    r"^Write GPU ([01]) ns:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$",
    re.MULTILINE,
)
_HITS = re.compile(
    r"^Expert hits :\s+([0-9]+(?:\.[0-9]+)?)%\s+\((\d+)/(\d+),\s+(\d+)\s+HtoD loads\)\s*$",
    re.MULTILINE,
)
_PAIR = re.compile(
    r"^Pair routes : gpu0\s+(\d+)\s+gpu1\s+(\d+)\s*$",
    re.MULTILINE,
)


class DecodeTimingError(ValueError):
    """The CLI log is missing a scored decode field."""


@dataclass(frozen=True)
class CardWrite:
    """One card's write-stage account, in nanoseconds."""

    gpu: int
    stages_ns: tuple[int, int, int, int, int]

    @property
    def largest(self) -> str:
        return STAGE_NAMES[max(range(5), key=lambda index: self.stages_ns[index])]

    @property
    def wait_share(self) -> float:
        total = sum(self.stages_ns)
        if total == 0:
            return 0.0
        return self.stages_ns[4] / total


@dataclass(frozen=True)
class DecodeTiming:
    """One scored decode log."""

    first_token: int
    decode_tok_s: float
    ms_per_token: float
    tokens: int
    cards: tuple[CardWrite, CardWrite]
    hit_pct: float | None = None
    pair_gpu0: int | None = None
    pair_gpu1: int | None = None


def parse_decode_log(text: str) -> DecodeTiming:
    """Read the first token, decode speed, and both write-stage lines."""
    token_match = _TOKEN.search(text)
    decode_match = _DECODE.search(text)
    writes = {int(match.group(1)): match for match in _WRITE.finditer(text)}
    if token_match is None:
        raise DecodeTimingError("missing First token")
    if decode_match is None:
        raise DecodeTimingError("missing Decode speed")
    if set(writes) != {0, 1}:
        raise DecodeTimingError("missing Write GPU 0 or Write GPU 1 stages")
    cards = tuple(
        CardWrite(
            gpu=gpu,
            stages_ns=tuple(int(writes[gpu].group(index)) for index in range(2, 7)),
        )
        for gpu in (0, 1)
    )
    hits = _HITS.search(text)
    pair = _PAIR.search(text)
    return DecodeTiming(
        first_token=int(token_match.group(1)),
        decode_tok_s=float(decode_match.group(1)),
        ms_per_token=float(decode_match.group(2)),
        tokens=int(decode_match.group(3)),
        cards=cards,  # type: ignore[arg-type]
        hit_pct=float(hits.group(1)) if hits else None,
        pair_gpu0=int(pair.group(1)) if pair else None,
        pair_gpu1=int(pair.group(2)) if pair else None,
    )


def describe(report: DecodeTiming) -> str:
    """One summary line plus the largest write stage on each card."""
    lines = [
        (
            f"decode: {report.decode_tok_s:.2f} tok/s; "
            f"{report.ms_per_token:.2f} ms/tok; "
            f"{report.tokens} tokens; first token {report.first_token}"
        )
    ]
    for card in report.cards:
        lines.append(
            f"GPU {card.gpu}: largest {card.largest}; "
            f"card wait {card.wait_share * 100:.1f}%"
        )
    if report.hit_pct is not None:
        lines.append(f"expert hits: {report.hit_pct:.2f}%")
    if report.pair_gpu0 is not None and report.pair_gpu1 is not None:
        lines.append(f"pair routes: gpu0 {report.pair_gpu0} gpu1 {report.pair_gpu1}")
    serial = 0.0
    total = 0.0
    for card in report.cards:
        total += sum(card.stages_ns)
        serial += sum(card.stages_ns) - card.stages_ns[4]
    if total:
        lines.append(f"serial remainder: {serial / total * 100:.1f}% of write-stage activity")
    return "\n".join(lines)


def score_failures(report: DecodeTiming) -> list[str]:
    """Reasons this log is not a usable decode baseline."""
    failures: list[str] = []
    if report.first_token != MATCH_TOKEN:
        failures.append(f"first token {report.first_token}, want {MATCH_TOKEN}")
    if report.tokens < MIN_DECODE_TOKENS:
        failures.append(
            f"decode tokens {report.tokens}, want at least {MIN_DECODE_TOKENS}"
        )
    if report.decode_tok_s <= 0:
        failures.append("decode speed is missing")
    return failures


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: decode_timing.py LOG", file=sys.stderr)
        return 64
    try:
        report = parse_decode_log(Path(argv[1]).read_text(encoding="utf-8", errors="replace"))
    except DecodeTimingError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(describe(report))
    failures = score_failures(report)
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
