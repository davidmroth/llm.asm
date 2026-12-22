"""Score the two-pass Q4 resident prefill log.

flash-next-gpu prints the cold expert fill on its own line, then times the
same 4096-token prompt again with those experts left on the cards. A run
counts when that second line is faster than the one-layer path, the first
token is the ChatML end marker, and most expert uses were already resident.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

MATCH_TOKEN = 248046
PROMPT_TOKENS = 4096
MIN_PREFILL_TOK_S = 550.0
MIN_SCORED_HIT_PERCENT = 50.0

_CACHE = "Expert cache"
_FILL = "Resident fill"
_PREFILL = "Prefill"
_TOKEN = "First token"
_HITS = "Expert hits"
_COLD_TOKEN = "Cold token"
_COLD_PARALLEL = "Cold parallel"
_WARM_PARALLEL = "Warm parallel"
_LABELS = {_CACHE, _FILL, _PREFILL, _TOKEN, _HITS, _COLD_TOKEN, _COLD_PARALLEL, _WARM_PARALLEL}


class ResidentLogError(ValueError):
    """The CLI log is missing a field, or a field is not the expected number."""


@dataclass(frozen=True)
class ResidentPrefill:
    """One scored resident-prefill log."""

    slots: int
    experts: int
    resident_percent: float
    vram_mib: float
    fill_ms: int | None
    prompt_tokens: int
    prefill_tok_s: float
    ttft_ms: float
    first_token: int
    hit_percent: float
    hits: int
    uses: int
    copies: int
    # Historical resident logs predate the two-pass correctness check.
    cold_token: int | None = None
    cold_parallel: int | None = None
    warm_parallel: int | None = None


def parse_resident_log(text: str) -> ResidentPrefill:
    """Read the cache, fill, prefill, token, and hit lines from a CLI log."""
    fields = _labeled_fields(text)
    slots, experts, resident_percent, vram_mib = _parse_cache(_required(fields, _CACHE))
    prompt_tokens, prefill_tok_s, ttft_ms = _parse_prefill(_required(fields, _PREFILL))
    hits, uses, copies, hit_percent = _parse_hits(_required(fields, _HITS))
    fill_ms = _parse_fill(fields[_FILL]) if _FILL in fields else None
    _expect_rounded(resident_percent, slots, experts, "resident percent")
    return ResidentPrefill(
        slots=slots,
        experts=experts,
        resident_percent=resident_percent,
        vram_mib=vram_mib,
        fill_ms=fill_ms,
        prompt_tokens=prompt_tokens,
        prefill_tok_s=prefill_tok_s,
        ttft_ms=ttft_ms,
        first_token=_whole(_required(fields, _TOKEN), "first token"),
        hit_percent=hit_percent,
        hits=hits,
        uses=uses,
        copies=copies,
        cold_token=_whole(fields[_COLD_TOKEN], _COLD_TOKEN) if _COLD_TOKEN in fields else None,
        cold_parallel=_parallel(fields, _COLD_PARALLEL),
        warm_parallel=_parallel(fields, _WARM_PARALLEL),
    )


def _parallel(fields: dict[str, str], label: str) -> int | None:
    if label not in fields:
        return None
    if fields[label] not in {"0", "1"}:
        raise ResidentLogError(f"{label} must be 0 or 1")
    return int(fields[label])


def gate_failures(report: ResidentPrefill) -> list[str]:
    """Reasons this log is not a resident-prefill result. Empty means it counts."""
    failures: list[str] = []
    if report.fill_ms is None:
        failures.append("resident fill was not printed on its own line")
    if report.prompt_tokens != PROMPT_TOKENS:
        failures.append(
            f"prompt is {report.prompt_tokens} tokens, want {PROMPT_TOKENS}"
        )
    if report.first_token != MATCH_TOKEN:
        failures.append(f"first token {report.first_token}, want {MATCH_TOKEN}")
    if report.cold_token is not None and report.cold_token != report.first_token:
        failures.append(f"cold token {report.cold_token} differs from warm token {report.first_token}")
    if report.prefill_tok_s <= MIN_PREFILL_TOK_S:
        failures.append(
            f"prefill {report.prefill_tok_s:.2f} tok/s is not above {MIN_PREFILL_TOK_S:.0f}"
        )
    if report.hit_percent < MIN_SCORED_HIT_PERCENT:
        failures.append(
            f"scored hit rate {report.hit_percent:.2f}% is below {MIN_SCORED_HIT_PERCENT:.0f}%"
        )
    return failures


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: resident_score.py LOG", file=sys.stderr)
        return 64
    text = Path(argv[1]).read_bytes().decode("utf-8", errors="replace")
    try:
        report = parse_resident_log(text)
    except ResidentLogError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(_summary(report))
    failures = gate_failures(report)
    for item in failures:
        print(item, file=sys.stderr)
    return 1 if failures else 0


def _summary(report: ResidentPrefill) -> str:
    fill = "absent" if report.fill_ms is None else f"{report.fill_ms} ms"
    return (
        f"fill {fill}; prefill {report.prefill_tok_s:.2f} tok/s; "
        f"token {report.first_token}; "
        f"hits {report.hit_percent:.2f}% "
        f"({report.hits}/{report.uses}, {report.copies} copies)"
    )


def _labeled_fields(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for raw in text.splitlines():
        label, sep, rest = raw.partition(":")
        key = " ".join(label.split())
        if sep and key in _LABELS and key not in found:
            found[key] = rest.strip()
    return found


def _required(fields: dict[str, str], label: str) -> str:
    try:
        return fields[label]
    except KeyError as exc:
        raise ResidentLogError(f"missing {label} line") from exc


def _split_marker(rest: str, label: str, marker: str) -> tuple[str, str]:
    head, sep, tail = rest.partition(marker)
    if not sep or head == "":
        raise ResidentLogError(f"{label} line is missing {marker!r}")
    return head.strip(), tail.strip()


def _number(token: str, label: str) -> float:
    try:
        return float(token)
    except ValueError as exc:
        raise ResidentLogError(f"{label} is not a number: {token}") from exc


def _whole(token: str, label: str) -> int:
    value = _number(token, label)
    if value != int(value):
        raise ResidentLogError(f"{label} is not a whole number: {token}")
    return int(value)


def _expect_rounded(printed: float, numer: int, denom: int, label: str) -> None:
    if denom == 0 or abs(printed - (numer * 100.0 / denom)) > 0.011:
        raise ResidentLogError(f"{label} {printed} does not match {numer}/{denom}")


def _parse_cache(rest: str) -> tuple[int, int, float, float]:
    counts, tail = _split_marker(rest, _CACHE, " experts (")
    slots_s, experts_s = _split_marker(counts, _CACHE, "/")
    percent_s, after = _split_marker(tail, _CACHE, "% resident, ")
    mib_s, _unit = _split_marker(after, _CACHE, " MiB")
    return (
        _whole(slots_s, "slots"),
        _whole(experts_s, "experts"),
        _number(percent_s, "resident percent"),
        _number(mib_s, "vram"),
    )


def _parse_fill(rest: str) -> int:
    millis, _unit = _split_marker(rest, _FILL, " ms")
    return _whole(millis, "resident fill")


def _parse_prefill(rest: str) -> tuple[int, float, float]:
    tokens_s, rest = _split_marker(rest, _PREFILL, " prompt tokens (")
    tok_s, rest = _split_marker(rest, _PREFILL, " tok/s, TTFT ")
    ttft_s, _unit = _split_marker(rest, _PREFILL, " ms)")
    return (
        _whole(tokens_s, "prompt tokens"),
        _number(tok_s, "tok/s"),
        _number(ttft_s, "ttft"),
    )


def _parse_hits(rest: str) -> tuple[int, int, int, float]:
    percent_s, rest = _split_marker(rest, _HITS, "% (")
    hits_s, rest = _split_marker(rest, _HITS, "/")
    uses_s, copies_s = _split_marker(rest, _HITS, ", ")
    copies_s, _tail = _split_marker(copies_s, _HITS, " HtoD loads)")
    hits = _whole(hits_s, "hits")
    uses = _whole(uses_s, "uses")
    copies = _whole(copies_s, "copies")
    if hits + copies != uses:
        raise ResidentLogError(f"hits {hits} plus copies {copies} is not {uses} uses")
    printed = _number(percent_s, "hit percent")
    _expect_rounded(printed, hits, uses, "hit percent")
    return hits, uses, copies, printed


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
