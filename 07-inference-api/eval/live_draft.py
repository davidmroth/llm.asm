"""Score a causal live-chat guesser from committed tokens only.

The lab grouped checker replays known future tokens. A live guesser may
see only the committed prefix. This scores prompt-lookup drafts on saved
live-chat tokens and never reads past the current decode position.
"""

from __future__ import annotations

import argparse
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

DRAFT_LIMIT = 8
DEFAULT_HISTORY_LIMIT = 4096
MIN_SUFFIX = 2
MAX_SUFFIX = 8
LIVE_CONTEXT_MIN = 110_080


@dataclass(frozen=True)
class DraftScore:
    rounds: int
    proposed: int
    accepted: int
    verified: int
    tokens_per_round: float
    accept_rate: float


@dataclass(frozen=True)
class LiveTurnDraft:
    request_id: int
    prompt_tokens: int
    generated_tokens: int
    scored_outputs: int
    history_limit: int
    score: DraftScore


def prompt_draft(
    history: list[int],
    known: int,
    history_limit: int = DEFAULT_HISTORY_LIMIT,
    draft_limit: int = DRAFT_LIMIT,
    min_suffix: int = MIN_SUFFIX,
) -> list[int]:
    """Propose up to draft_limit tokens from the newest longest suffix match."""
    if known < min_suffix or draft_limit <= 0:
        return []
    start = known - history_limit if history_limit and known > history_limit else 0
    best = min_suffix - 1
    next_index = known
    end = known
    while end > start + best + 1:
        end -= 1
        matched = 0
        while (
            matched < MAX_SUFFIX
            and matched < end - start
            and history[end - matched - 1] == history[known - matched - 1]
        ):
            matched += 1
        if matched > best:
            best = matched
            next_index = end
            if best == MAX_SUFFIX:
                break
    count = known - next_index
    if count > draft_limit:
        count = draft_limit
    if count <= 0:
        return []
    return history[next_index : next_index + count]


def prompt_draft_indexed(
    history: list[int],
    known: int,
    suffix_ends: dict[tuple[int, ...], list[int]],
    history_limit: int = DEFAULT_HISTORY_LIMIT,
    draft_limit: int = DRAFT_LIMIT,
    min_suffix: int = MIN_SUFFIX,
) -> list[int]:
    """Same guesses as prompt_draft, using the newest earlier suffix end."""
    if known < min_suffix or draft_limit <= 0:
        return []
    start = known - history_limit if history_limit and known > history_limit else 0
    best = min_suffix - 1
    next_index = known
    for length in range(MAX_SUFFIX, min_suffix - 1, -1):
        if known - length < start:
            continue
        suffix = tuple(history[known - length : known])
        end = newest_suffix_end(suffix_ends.get(suffix), known, start, length)
        if end is None:
            continue
        if end > start + best and length > best:
            best = length
            next_index = end
            break
    count = known - next_index
    if count > draft_limit:
        count = draft_limit
    if count <= 0:
        return []
    return history[next_index : next_index + count]


def newest_suffix_end(
    ends: list[int] | None,
    known: int,
    start: int,
    length: int,
) -> int | None:
    if not ends:
        return None
    for end in reversed(ends):
        if end < known and end - length >= start:
            return end
    return None


def remember_suffixes(
    history: list[int],
    known: int,
    suffix_ends: dict[tuple[int, ...], list[int]],
    history_limit: int,
) -> None:
    start = known - history_limit if history_limit and known > history_limit else 0
    for length in range(MIN_SUFFIX, MAX_SUFFIX + 1):
        if known - length < start:
            continue
        suffix_ends.setdefault(tuple(history[known - length : known]), []).append(known)


def score_draft(
    prompt: list[int],
    outputs: list[int],
    history_limit: int = DEFAULT_HISTORY_LIMIT,
    draft_limit: int = DRAFT_LIMIT,
    min_suffix: int = MIN_SUFFIX,
) -> DraftScore:
    """Replay speculative rounds. The first output is already known from prefill."""
    if len(outputs) < 2:
        return DraftScore(0, 0, 0, 0, 0.0, 0.0)
    history = list(prompt)
    history.append(outputs[0])
    suffix_ends: dict[tuple[int, ...], list[int]] = {}
    window = history_limit if history_limit > 0 else 0
    for known in range(MIN_SUFFIX, len(history)):
        remember_suffixes(history, known, suffix_ends, 0)
    rounds = proposed = accepted_total = verified = 0
    position = 1
    while position < len(outputs):
        guesses = prompt_draft_indexed(
            history, len(history), suffix_ends, window, draft_limit, min_suffix
        )
        remaining = len(outputs) - position
        if len(guesses) >= remaining:
            guesses = guesses[: remaining - 1]
        accepted = 0
        while accepted < len(guesses) and guesses[accepted] == outputs[position + accepted]:
            accepted += 1
        rounds += 1
        proposed += len(guesses)
        verified += len(guesses) + 1
        accepted_total += accepted
        remember_suffixes(history, len(history), suffix_ends, 0)
        history.extend(outputs[position : position + accepted + 1])
        for known in range(len(history) - accepted, len(history)):
            remember_suffixes(history, known, suffix_ends, 0)
        position += accepted + 1
    tokens_per_round = 1.0 + (accepted_total / rounds) if rounds else 0.0
    accept_rate = (accepted_total / proposed) if proposed else 0.0
    return DraftScore(rounds, proposed, accepted_total, verified, tokens_per_round, accept_rate)


def read_token_file(path: Path) -> list[int]:
    payload = path.read_bytes()
    if len(payload) % 4:
        raise ValueError(f"{path} is not a whole number of token ids")
    count = len(payload) // 4
    return list(struct.unpack(f"<{count}I", payload))


def score_live_turns(
    tokens: list[int],
    turns: list[dict],
    history_limit: int = DEFAULT_HISTORY_LIMIT,
    draft_limit: int = DRAFT_LIMIT,
    min_suffix: int = MIN_SUFFIX,
) -> list[LiveTurnDraft]:
    scored: list[LiveTurnDraft] = []
    for turn in turns:
        prompt_tokens = int(turn.get("prompt") or 0)
        generated = int(turn.get("generated") or 0)
        request_id = int(turn.get("id") or 0)
        if prompt_tokens < LIVE_CONTEXT_MIN or generated < 2:
            continue
        if prompt_tokens >= len(tokens):
            continue
        outputs = tokens[prompt_tokens : min(len(tokens), prompt_tokens + generated)]
        if len(outputs) < 2:
            continue
        score = score_draft(
            tokens[:prompt_tokens], outputs, history_limit, draft_limit, min_suffix
        )
        scored.append(
            LiveTurnDraft(
                request_id=request_id,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated,
                scored_outputs=len(outputs),
                history_limit=history_limit,
                score=score,
            )
        )
    return scored


def summarize(rows: list[LiveTurnDraft]) -> dict:
    rounds = sum(row.score.rounds for row in rows)
    proposed = sum(row.score.proposed for row in rows)
    accepted = sum(row.score.accepted for row in rows)
    verified = sum(row.score.verified for row in rows)
    outputs = sum(row.scored_outputs for row in rows)
    return {
        "turns": len(rows),
        "scored_outputs": outputs,
        "rounds": rounds,
        "proposed": proposed,
        "accepted": accepted,
        "verified": verified,
        "tokens_per_round": (1.0 + accepted / rounds) if rounds else 0.0,
        "accept_rate": (accepted / proposed) if proposed else 0.0,
        "history_limit": rows[0].history_limit if rows else DEFAULT_HISTORY_LIMIT,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--turns", type=Path, required=True)
    parser.add_argument("--history-limit", type=int, default=DEFAULT_HISTORY_LIMIT)
    options = parser.parse_args(argv)
    tokens = read_token_file(options.tokens)
    turns = json.loads(options.turns.read_text())
    rows = score_live_turns(tokens, turns, options.history_limit)
    print(json.dumps({"summary": summarize(rows), "turns": [asdict(row) for row in rows]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
