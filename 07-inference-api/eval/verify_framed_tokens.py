#!/usr/bin/env python3
"""Count Flash Next tokens in a captured framed prompt."""
from __future__ import annotations

import sys
from pathlib import Path

from tokenizers import Tokenizer


def token_count(framed: bytes, tokenizer: Tokenizer) -> int:
    frames = framed
    total = 0
    while frames:
        word = int.from_bytes(frames[:4], "little")
        frames = frames[4:]
        if word == 0:
            if frames:
                raise RuntimeError("trailing bytes after framed prompt")
            break
        if word & 0x80000000:
            total += 1
            continue
        text = frames[:word].decode()
        frames = frames[word:]
        total += len(tokenizer.encode(text, add_special_tokens=False).ids)
    return total


def main() -> int:
    tokenizer = Tokenizer.from_file(sys.argv[1])
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    expected = {"tw-3505-framed.bin": 64388, "tw-3506-framed.bin": 66632}
    failed = False
    for name, want in expected.items():
        path = Path(sys.argv[2]) / name
        got = token_count(path.read_bytes(), tokenizer)
        print(f"{name} tokens={got} expected={want} bytes={path.stat().st_size}")
        if got != want:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
