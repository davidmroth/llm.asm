#!/usr/bin/env python3
"""Stub Q4D3 worker that records framed prompts from the production API."""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

OUT_DIR = Path(os.environ.get("FRAMED_CAPTURE_DIR", "/home/bot/asm-cuda-719-repro"))
CONTEXT = 524288
READY = 0xFFFFFFFB
PROGRESS = 0xFFFFFFFF


def read_exact(stream, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError(f"stdin closed after {len(data)} of {size} bytes")
    return data


def read_u32(stream) -> int:
    return struct.unpack("<I", read_exact(stream, 4))[0]


def write_u32(stream, value: int) -> None:
    stream.write(struct.pack("<I", value))
    stream.flush()


def read_framed(stream) -> bytes:
    framed = bytearray()
    while True:
        word = read_u32(stream)
        framed.extend(struct.pack("<I", word))
        if word == 0:
            return bytes(framed)
        if word & 0x80000000:
            continue
        framed.extend(read_exact(stream, word))


def serve_request(stdin, stdout, index: int) -> None:
    limit_word = read_u32(stdin)
    framed = read_framed(stdin)
    if limit_word & (1 << 30):
        raise RuntimeError("vision frames are not supported by the capture worker")
    path = OUT_DIR / f"tw-framed-{index}.bin"
    path.write_bytes(framed)
    prompt = 8
    cached = 0
    write_u32(stdout, prompt)
    write_u32(stdout, cached)
    stdout.write(b"\x00" * (prompt * 4))
    stdout.flush()
    ready = False
    generated = 0
    limit = limit_word & 0x0FFFFFFF
    while True:
        grant = read_u32(stdin)
        if grant == 0:
            write_u32(stdout, 0)
            break
        if not ready:
            write_u32(stdout, PROGRESS)
            write_u32(stdout, READY)
            ready = True
            continue
        stdout.write(struct.pack("<I", 2))
        stdout.write(b"x")
        stdout.flush()
        generated += 1
        if generated >= max(limit, 1):
            # The API cancels after the limit; keep serving until that grant.
            continue
    print(f"captured index={index} bytes={len(framed)} path={path}", file=sys.stderr, flush=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    stdout.write(b"Q4D3")
    write_u32(stdout, CONTEXT)
    index = 0
    try:
        while True:
            serve_request(stdin, stdout, index)
            index += 1
    except EOFError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
