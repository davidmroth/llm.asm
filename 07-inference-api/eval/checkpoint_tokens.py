"""Read live prefix token IDs out of a Q4S3 disk checkpoint.

A checkpoint file is a 32-byte checksum, then `depth` little-endian token
IDs, then the raw snapshot. The filename is the rolling BLAKE3 of the
model scope plus each 256-token block, so the depth can be recovered
without guessing from snapshot bytes.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

from blake3_hash import Hasher

PROTOCOL_MODE = b"Q4S3"
DELTA_MAGIC = b"Q4SD0001"
CHECKSUM_LEN = 32
TOKENS_PER_BLOCK = 256
BYTES_PER_TOKEN = 4
BLOCK_BYTES = TOKENS_PER_BLOCK * BYTES_PER_TOKEN
MIN_TAIL_BYTES = 8 * BYTES_PER_TOKEN
VOCAB_SIZE = 248_320
CONTEXT_TOKENS = 524_288
FLASH_NEXT_Q4_FLAG = b"--dual-gpu"


class CheckpointError(ValueError):
    """The checkpoint bytes or recovered depth are not usable."""


def terminal_depth(token_count: int) -> int:
    """Match the API rule: drop an 8-token tail, then floor to 256."""
    byte_len = token_count * BYTES_PER_TOKEN
    return max(0, byte_len - MIN_TAIL_BYTES) // BLOCK_BYTES * TOKENS_PER_BLOCK


def hash_launch_file(hasher: Hasher, path: Path) -> None:
    resolved = path.resolve()
    meta = resolved.stat()
    hasher.update(os.fsencode(resolved))
    hasher.update(meta.st_size.to_bytes(8, "little"))
    hasher.update(meta.st_mtime_ns.to_bytes(16, "little"))


def model_scope(model_files: list[Path], profile_flag: bytes = FLASH_NEXT_Q4_FLAG) -> bytes:
    """Hash the same model-file identity the API uses for Q4 checkpoints."""
    hasher = Hasher()
    hasher.update(PROTOCOL_MODE)
    hasher.update(profile_flag)
    for path in model_files:
        hash_launch_file(hasher, path)
    return hasher.digest()


def delta_scope(scope: bytes) -> bytes:
    """Derive the namespace the API writes self-describing checkpoints under."""
    hasher = Hasher()
    hasher.update(DELTA_MAGIC)
    hasher.update(scope)
    return hasher.digest()


def worker_scope(command_files: list[Path], profile_flag: bytes = FLASH_NEXT_Q4_FLAG) -> bytes:
    """Legacy identity that also hashed the worker binary path."""
    return model_scope(command_files, profile_flag)


def prefix_filename(scope: bytes, tokens: list[int], depth: int) -> str:
    hasher = Hasher()
    hasher.update(scope)
    for start in range(0, depth, TOKENS_PER_BLOCK):
        block = tokens[start : start + TOKENS_PER_BLOCK]
        hasher.update(struct.pack(f"<{TOKENS_PER_BLOCK}I", *block))
    return hasher.hexdigest()


def read_prefix_tokens(path: Path, depth: int) -> list[int]:
    if depth <= 0 or depth % TOKENS_PER_BLOCK:
        raise CheckpointError(f"checkpoint depth must be a positive multiple of 256, got {depth}")
    needed = CHECKSUM_LEN + depth * BYTES_PER_TOKEN
    with path.open("rb") as handle:
        header = handle.read(needed)
    if len(header) < needed:
        raise CheckpointError(f"{path} is shorter than depth {depth}")
    tokens = list(struct.unpack_from(f"<{depth}I", header, CHECKSUM_LEN))
    bad = next((token for token in tokens if token >= VOCAB_SIZE), None)
    if bad is not None:
        raise CheckpointError(f"checkpoint token {bad} is outside vocab {VOCAB_SIZE}")
    return tokens


def recover_depth(path: Path, scopes: list[bytes]) -> int:
    """Return the unique 256-aligned depth whose rolling hash matches the filename."""
    wanted = path.stem
    size = path.stat().st_size
    file_depth = ((size - CHECKSUM_LEN) // BYTES_PER_TOKEN) // TOKENS_PER_BLOCK * TOKENS_PER_BLOCK
    max_depth = min(file_depth, CONTEXT_TOKENS)
    if max_depth < TOKENS_PER_BLOCK:
        raise CheckpointError(f"{path} is too small to hold a prefix block")
    matches: list[int] = []
    with path.open("rb") as handle:
        for scope in scopes:
            handle.seek(CHECKSUM_LEN)
            hasher = Hasher()
            hasher.update(scope)
            depth = 0
            while depth + TOKENS_PER_BLOCK <= max_depth:
                block = handle.read(BLOCK_BYTES)
                if len(block) != BLOCK_BYTES:
                    break
                hasher.update(block)
                depth += TOKENS_PER_BLOCK
                if hasher.hexdigest() == wanted:
                    matches.append(depth)
                    break
    unique = sorted(set(matches))
    if len(unique) != 1:
        raise CheckpointError(f"{path.name} matched depths {unique}")
    return unique[0]


def newest_checkpoint(directory: Path) -> Path:
    files = list(directory.glob("*.q4kv")) + list(directory.glob("*.q4anchor"))
    if not files:
        raise CheckpointError(f"no checkpoints in {directory}")
    return max(files, key=lambda path: path.stat().st_mtime)


def load_live_prefix(path: Path, model: Path, ple: Path) -> tuple[int, list[int]]:
    scope = model_scope([model, ple])
    depth = recover_depth(path, [delta_scope(scope), scope])
    return depth, read_prefix_tokens(path, depth)


def live_turn_slice(tokens: list[int], cached: int, new_tokens: int) -> list[int]:
    """Return the cached prefix plus the next new tokens from the same live prompt."""
    end = cached + new_tokens
    if cached < TOKENS_PER_BLOCK or cached % TOKENS_PER_BLOCK:
        raise CheckpointError(f"cached depth {cached} is not a 256-token boundary")
    if end > len(tokens):
        raise CheckpointError(
            f"need {end} live tokens for cached {cached} plus {new_tokens} new, have {len(tokens)}"
        )
    return tokens[:end]


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--kv-dir", type=Path, default=Path("/home/bot/.local/llm-api/kv"))
    parser.add_argument("--model", type=Path, default=Path("/data/models/flash.TFLbiB/flash-next.asmbin"))
    parser.add_argument("--ple", type=Path, default=Path("/home/bot/models/flash-next.asmbin.ple.bin"))
    parser.add_argument("--cached", type=int, default=117_760)
    parser.add_argument("--new-tokens", type=int, default=1_024)
    options = parser.parse_args(argv)
    path = options.checkpoint or newest_checkpoint(options.kv_dir)
    depth, tokens = load_live_prefix(path, options.model, options.ple)
    prompt = live_turn_slice(tokens, options.cached, options.new_tokens)
    print(
        json.dumps(
            {
                "checkpoint": path.name,
                "depth": depth,
                "cached": options.cached,
                "new_tokens": options.new_tokens,
                "prompt_tokens": len(prompt),
                "first_token": prompt[0],
                "last_token": prompt[-1],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
