#!/usr/bin/env python3
"""Prefill TotalWar 3505, restore 3506, then force the saved crash thinking tokens."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

WORKER = "/home/bot/.local/llm-api/releases/crash-safeguards-579c3d2/flash-next-worker"
MODEL = "/data/models/flash.TFLbiB/flash-next.asmbin"
PLE = "/home/bot/models/flash-next.asmbin.ple.bin"
REPRO_DIR = Path("/home/bot/asm-cuda-719-repro")
FIRST_FRAMED = REPRO_DIR / "tw-3505-framed.bin"
SECOND_FRAMED = REPRO_DIR / "tw-3506-framed.bin"
FORCE_TOKENS = REPRO_DIR / "tw-3506-thinking-tokens.json"
TARGET_FIRST_PROMPT = 64388
TARGET_SECOND_PROMPT = 66632
TARGET_CACHED = 64256
PROGRESS = 0xFFFFFFFF
READY = 0xFFFFFFFB
PROTOCOL_ERROR = 0xFFFFFFFA
EXTRA_SAMPLE_TOKENS = 8


def write_u32(pipe, value: int) -> None:
    pipe.write(struct.pack("<I", value))
    pipe.flush()


def read_u32(pipe) -> int:
    data = pipe.read(4)
    if len(data) != 4:
        raise RuntimeError(f"worker stdout closed after {len(data)} bytes")
    return struct.unpack("<I", data)[0]


def read_exact(pipe, size: int) -> bytes:
    data = pipe.read(size)
    if len(data) != size:
        raise RuntimeError(f"worker stdout closed while reading {size} bytes")
    return data


def send_framed(stdin, stdout, framed: bytes, limit: int) -> tuple[int, int]:
    write_u32(stdin, limit)
    stdin.write(framed)
    stdin.flush()
    prompt = read_u32(stdout)
    cached = read_u32(stdout)
    if prompt == 0:
        raise RuntimeError("worker rejected the framed prompt")
    read_exact(stdout, prompt * 4)
    print(f"prefill_ready prompt={prompt} cached={cached}", flush=True)
    return prompt, cached


def decode_until(
    stdin,
    stdout,
    *,
    prompt: int,
    cached: int,
    force_tokens: list[int] | None,
    sample_tokens: int,
) -> dict[str, int]:
    generated = 0
    ready = False
    forced = 0
    target = (len(force_tokens) if force_tokens else 0) + sample_tokens
    started = time.time()
    while True:
        if generated >= target:
            # A zero grant cancels the request and returns to the worker loop
            # without a stop frame.
            write_u32(stdin, 0)
            break
        if force_tokens is not None and ready and forced < len(force_tokens):
            write_u32(stdin, force_tokens[forced] | 0x80000000)
        else:
            write_u32(stdin, 1)
        frame = read_u32(stdout)
        if frame == PROGRESS:
            print(f"prefill_progress prompt={prompt} cached={cached}", flush=True)
            continue
        if frame == READY:
            ready = True
            print(f"ready_to_write prompt={prompt} cached={cached}", flush=True)
            continue
        if frame == PROTOCOL_ERROR:
            raise RuntimeError("worker rejected a grant")
        if frame == 0:
            break
        if frame > 65537:
            raise RuntimeError(f"unexpected worker frame {frame:#x}")
        read_exact(stdout, frame - 1)
        generated += 1
        if force_tokens is not None and ready and forced < len(force_tokens):
            forced += 1
        if generated % 50 == 0 or generated == len(force_tokens or []):
            print(
                f"generated {generated} forced={forced} prompt={prompt} cached={cached}",
                flush=True,
            )
    return {
        "prompt": prompt,
        "cached": cached,
        "generated": generated,
        "forced": forced,
        "ready": int(ready),
        "elapsed_ms": int((time.time() - started) * 1000),
    }


def main() -> int:
    force_tokens = json.loads(FORCE_TOKENS.read_text(encoding="utf-8"))
    if len(force_tokens) != 1183:
        raise RuntimeError(f"expected 1183 crash tokens, got {len(force_tokens)}")
    log_path = REPRO_DIR / "worker-force-crash.log"
    env = os.environ.copy()
    env["ASM_MOE_V1"] = "0"
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    with open(log_path, "wb") as log:
        worker = subprocess.Popen(
            [WORKER, MODEL, PLE, "Q4D3", "--dual-gpu"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
        )
        assert worker.stdin is not None and worker.stdout is not None
        version = read_exact(worker.stdout, 4)
        context = read_u32(worker.stdout)
        if version != b"Q4D3":
            raise RuntimeError(f"unexpected worker version {version!r}")
        print(f"worker_ready context={context}", flush=True)

        first_prompt, first_cached = send_framed(
            worker.stdin, worker.stdout, FIRST_FRAMED.read_bytes(), 8
        )
        first = decode_until(
            worker.stdin,
            worker.stdout,
            prompt=first_prompt,
            cached=first_cached,
            force_tokens=None,
            sample_tokens=4,
        )
        print(f"first {first}", flush=True)
        if first["prompt"] != TARGET_FIRST_PROMPT:
            raise RuntimeError(f"3505 prompt {first['prompt']}, expected {TARGET_FIRST_PROMPT}")

        second_prompt, second_cached = send_framed(
            worker.stdin, worker.stdout, SECOND_FRAMED.read_bytes(), 1500
        )
        print(
            f"second_prefill prompt={second_prompt} cached={second_cached}",
            flush=True,
        )
        if second_prompt != TARGET_SECOND_PROMPT:
            raise RuntimeError(
                f"3506 prompt {second_prompt}, expected {TARGET_SECOND_PROMPT}"
            )
        if second_cached < TARGET_CACHED:
            raise RuntimeError(
                f"3506 cached {second_cached}, expected at least {TARGET_CACHED}"
            )
        second = decode_until(
            worker.stdin,
            worker.stdout,
            prompt=second_prompt,
            cached=second_cached,
            force_tokens=force_tokens,
            sample_tokens=EXTRA_SAMPLE_TOKENS,
        )
        print(f"second {second}", flush=True)
        if second["forced"] != 1183:
            raise RuntimeError(f"forced {second['forced']} tokens, expected 1183")

        worker.stdin.close()
        try:
            status = worker.wait(timeout=30)
        except subprocess.TimeoutExpired:
            worker.kill()
            status = worker.wait()
        print(f"worker_exit={status}", flush=True)
        return 0 if status == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
