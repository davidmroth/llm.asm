"""Prepare a live-shaped grouped Q4 prompt from saved prefix checkpoints.

The grouped checker needs the same shape as the live coding chat: about
110K cached tokens, about 1K new tokens, then thousands of generated
tokens. This writes the binary token file and, when present, the matching
restore checkpoint.
"""

from __future__ import annotations

import argparse
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

from checkpoint_tokens import (
    CheckpointError,
    live_turn_slice,
    load_live_prefix,
    newest_checkpoint,
    recover_depth,
    model_scope,
)
from live_turn import CACHED_MIN
from worker_live_turn import DEFAULT_GENERATE, DEFAULT_NEW_TOKENS, choose_cached

DEFAULT_MODEL = Path("/data/models/flash.TFLbiB/flash-next.asmbin")
DEFAULT_PLE = Path("/home/bot/models/flash-next.asmbin.ple.bin")
DEFAULT_KV = Path("/home/bot/.local/llm-api/kv")


@dataclass(frozen=True)
class LiveLookahead:
    checkpoint: str
    restore_checkpoint: str | None
    depth: int
    cached: int
    new_tokens: int
    prompt_tokens: int
    generate: int
    token_file: str


def checkpoint_depths(directory: Path, model: Path, ple: Path) -> list[tuple[int, Path]]:
    scope = model_scope([model, ple])
    found: list[tuple[int, Path]] = []
    for path in list(directory.glob("*.q4kv")) + list(directory.glob("*.q4anchor")):
        try:
            found.append((recover_depth(path, [scope]), path))
        except CheckpointError:
            continue
    return sorted(found, key=lambda item: (item[0], item[1].stat().st_mtime))


def restore_checkpoint_for(depths: list[tuple[int, Path]], cached: int) -> Path | None:
    matches = [path for depth, path in depths if depth == cached]
    return matches[-1] if matches else None


def write_token_file(path: Path, tokens: list[int]) -> None:
    path.write_bytes(struct.pack(f"<{len(tokens)}I", *tokens))


def prepare_live_lookahead(
    kv_dir: Path,
    model: Path,
    ple: Path,
    token_file: Path,
    cached: int | None = None,
    new_tokens: int = DEFAULT_NEW_TOKENS,
    generate: int = DEFAULT_GENERATE,
) -> LiveLookahead:
    newest = newest_checkpoint(kv_dir)
    depth, tokens = load_live_prefix(newest, model, ple)
    preferred = cached if cached is not None else 117_760
    cached_depth = choose_cached(depth, preferred, new_tokens)
    if cached_depth < CACHED_MIN:
        raise CheckpointError(f"cached depth {cached_depth} is below the live {CACHED_MIN}-token shape")
    prompt = live_turn_slice(tokens, cached_depth, new_tokens)
    write_token_file(token_file, prompt)
    restore = restore_checkpoint_for(checkpoint_depths(kv_dir, model, ple), cached_depth)
    return LiveLookahead(
        checkpoint=newest.name,
        restore_checkpoint=None if restore is None else str(restore),
        depth=depth,
        cached=cached_depth,
        new_tokens=new_tokens,
        prompt_tokens=len(prompt),
        generate=generate,
        token_file=str(token_file),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kv-dir", type=Path, default=DEFAULT_KV)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--ple", type=Path, default=DEFAULT_PLE)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--cached", type=int)
    parser.add_argument("--new-tokens", type=int, default=DEFAULT_NEW_TOKENS)
    parser.add_argument("--generate", type=int, default=DEFAULT_GENERATE)
    options = parser.parse_args(argv)
    prepared = prepare_live_lookahead(
        options.kv_dir,
        options.model,
        options.ple,
        options.token_file,
        options.cached,
        options.new_tokens,
        options.generate,
    )
    print(json.dumps(asdict(prepared)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
