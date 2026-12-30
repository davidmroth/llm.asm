"""Prepare or run a live-shaped Q4 turn from a saved prefix checkpoint.

The prepared prompt reuses a ~110K cached prefix, then about 1K new tokens.
Isolated GPU execution stays blocked while the live chat is active unless
the pause is approved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from checkpoint_tokens import live_turn_slice, load_live_prefix, newest_checkpoint
from gpu_pause_guard import PauseBlocked, approval_granted, fetch_dashboard, require_exclusive_gpu_pause
from live_turn import CACHED_MIN, GENERATED_MIN, LIVE_CONVERSATION_ID, load_dashboard, score_history

DEFAULT_NEW_TOKENS = 1_024
DEFAULT_GENERATE = 2_048
DEFAULT_MODEL = Path("/data/models/flash.TFLbiB/flash-next.asmbin")
DEFAULT_PLE = Path("/home/bot/models/flash-next.asmbin.ple.bin")
DEFAULT_KV = Path("/home/bot/.local/llm-api/kv")


def choose_cached(depth: int, preferred: int, new_tokens: int) -> int:
    cached = preferred if preferred >= CACHED_MIN else CACHED_MIN
    cached = cached - (cached % 256)
    if cached + new_tokens > depth:
        cached = ((depth - new_tokens) // 256) * 256
    if cached < CACHED_MIN:
        raise ValueError(f"checkpoint depth {depth} cannot host a live-shaped cached prefix")
    return cached


def prepare_live_turn(
    checkpoint: Path,
    model: Path,
    ple: Path,
    cached: int,
    new_tokens: int = DEFAULT_NEW_TOKENS,
    generate: int = DEFAULT_GENERATE,
) -> dict[str, object]:
    depth, tokens = load_live_prefix(checkpoint, model, ple)
    cached = choose_cached(depth, cached, new_tokens)
    prompt = live_turn_slice(tokens, cached, new_tokens)
    if generate < GENERATED_MIN:
        raise ValueError(f"live-shaped decode needs at least {GENERATED_MIN} generated tokens")
    return {
        "checkpoint": checkpoint.name,
        "depth": depth,
        "cached": cached,
        "new_tokens": new_tokens,
        "prompt_tokens": len(prompt),
        "generate": generate,
        "first_token": prompt[0],
        "last_token": prompt[-1],
        "tokens": prompt,
    }


def preferred_cached(dashboard: dict[str, object] | None) -> int:
    if not dashboard:
        return 117_760
    score = score_history(dashboard.get("history") or [], LIVE_CONVERSATION_ID)
    if score.latest is None:
        return 117_760
    return score.latest.cached


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--kv-dir", type=Path, default=DEFAULT_KV)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--ple", type=Path, default=DEFAULT_PLE)
    parser.add_argument("--dashboard", default="http://127.0.0.1:8081/dashboard/data")
    parser.add_argument("--new-tokens", type=int, default=DEFAULT_NEW_TOKENS)
    parser.add_argument("--generate", type=int, default=DEFAULT_GENERATE)
    parser.add_argument("--run-isolated", action="store_true")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args(argv)
    dashboard = None
    try:
        dashboard = load_dashboard(options.dashboard)
    except OSError:
        dashboard = None
    checkpoint = options.checkpoint or newest_checkpoint(options.kv_dir)
    prepared = prepare_live_turn(
        checkpoint,
        options.model,
        options.ple,
        preferred_cached(dashboard),
        options.new_tokens,
        options.generate,
    )
    public = {key: value for key, value in prepared.items() if key != "tokens"}
    if options.out:
        options.out.write_text(json.dumps(prepared), encoding="utf-8")
    print(json.dumps(public))
    if not options.run_isolated:
        return 0
    try:
        require_exclusive_gpu_pause(
            dashboard or fetch_dashboard(options.dashboard),
            approved=approval_granted(),
        )
    except PauseBlocked as error:
        print(error, file=__import__("sys").stderr)
        return 1
    print("isolated live-shaped GPU run is approved but not started by this scorer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
