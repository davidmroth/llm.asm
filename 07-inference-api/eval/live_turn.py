"""Score live coding-chat turns whose shape matches production wait time.

A live-shaped turn reuses about 110K cached tokens, adds about 1K new
prompt tokens, then writes thousands of reply tokens. Short synthetic
benches do not stand in for that wait.
"""

from __future__ import annotations

import argparse
import json
import statistics
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

LIVE_CONVERSATION_ID = "01a2a420-136a-7043-a505-e5335c358e19"
CACHED_MIN = 110_080
NEW_TOKENS_MIN = 512
NEW_TOKENS_MAX = 2_048
GENERATED_MIN = 2_048
DEFAULT_DASHBOARD = "http://127.0.0.1:8081/dashboard/data"


@dataclass(frozen=True)
class LiveTurn:
    request_id: int
    prompt: int
    cached: int
    new_tokens: int
    generated: int
    prefill_s: float
    decode_s: float
    decode_tok_s: float
    decode_dominated: bool


@dataclass(frozen=True)
class LiveTurnScore:
    conversation_id: str
    live_shaped: int
    latest: LiveTurn | None
    median_prefill_s: float | None
    median_decode_s: float | None
    decode_dominated: int


def new_prompt_tokens(row: dict[str, Any]) -> int:
    return max(0, int(row.get("prompt") or 0) - int(row.get("cached") or 0))


def is_live_shaped(row: dict[str, Any], conversation_id: str = LIVE_CONVERSATION_ID) -> bool:
    if row.get("status") != "ok":
        return False
    if conversation_id and row.get("conversation_id") != conversation_id:
        return False
    cached = int(row.get("cached") or 0)
    generated = int(row.get("generated") or 0)
    added = new_prompt_tokens(row)
    return (
        cached >= CACHED_MIN
        and NEW_TOKENS_MIN <= added <= NEW_TOKENS_MAX
        and generated >= GENERATED_MIN
    )


def turn_from_row(row: dict[str, Any]) -> LiveTurn:
    prefill_s = float(row.get("prefill_us") or 0) / 1_000_000
    decode_s = float(row.get("decode_us") or 0) / 1_000_000
    generated = int(row.get("generated") or 0)
    decode_tokens = int(row.get("decode_tokens") or max(generated - 1, 0))
    decode_tok_s = (decode_tokens / decode_s) if decode_s > 0 else 0.0
    return LiveTurn(
        request_id=int(row["id"]),
        prompt=int(row.get("prompt") or 0),
        cached=int(row.get("cached") or 0),
        new_tokens=new_prompt_tokens(row),
        generated=generated,
        prefill_s=prefill_s,
        decode_s=decode_s,
        decode_tok_s=decode_tok_s,
        decode_dominated=decode_s > prefill_s,
    )


def score_history(
    history: Iterable[dict[str, Any]],
    conversation_id: str = LIVE_CONVERSATION_ID,
) -> LiveTurnScore:
    turns = [turn_from_row(row) for row in history if is_live_shaped(row, conversation_id)]
    latest = turns[-1] if turns else None
    return LiveTurnScore(
        conversation_id=conversation_id,
        live_shaped=len(turns),
        latest=latest,
        median_prefill_s=statistics.median(turn.prefill_s for turn in turns) if turns else None,
        median_decode_s=statistics.median(turn.decode_s for turn in turns) if turns else None,
        decode_dominated=sum(1 for turn in turns if turn.decode_dominated),
    )


def load_dashboard(source: str) -> dict[str, Any]:
    if source.startswith("http://") or source.startswith("https://"):
        with urllib.request.urlopen(source, timeout=10) as reply:
            return json.load(reply)
    return json.loads(Path(source).read_text(encoding="utf-8"))


def describe(score: LiveTurnScore) -> str:
    if score.latest is None:
        return (
            f"live-shaped turns: 0 for conversation {score.conversation_id}. "
            "Need cached >= 110080, 512-2048 new tokens, and >= 2048 generated."
        )
    latest = score.latest
    return (
        f"live-shaped turns: {score.live_shaped}; "
        f"latest #{latest.request_id} prompt {latest.prompt} cached {latest.cached} "
        f"new {latest.new_tokens} generated {latest.generated}; "
        f"prefill {latest.prefill_s:.2f}s decode {latest.decode_s:.2f}s "
        f"({latest.decode_tok_s:.1f} tok/s); "
        f"median prefill {score.median_prefill_s:.2f}s decode {score.median_decode_s:.2f}s; "
        f"decode-dominated {score.decode_dominated}/{score.live_shaped}"
    )


def score_payload(score: LiveTurnScore) -> dict[str, Any]:
    payload = asdict(score)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard", default=DEFAULT_DASHBOARD)
    parser.add_argument("--conversation", default=LIVE_CONVERSATION_ID)
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)
    dashboard = load_dashboard(options.dashboard)
    score = score_history(dashboard.get("history") or [], options.conversation)
    if options.json:
        print(json.dumps(score_payload(score), indent=2))
    else:
        print(describe(score))
    return 0 if score.latest is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
