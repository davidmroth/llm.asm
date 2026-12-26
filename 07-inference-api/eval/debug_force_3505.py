#!/usr/bin/env python3
"""Trace the 3505 framed-prompt worker handshake and prefill grants."""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import time
from pathlib import Path

WORKER = "/home/bot/.local/llm-api/releases/crash-safeguards-579c3d2/flash-next-worker"
MODEL = "/data/models/flash.TFLbiB/flash-next.asmbin"
PLE = "/home/bot/models/flash-next.asmbin.ple.bin"
FRAMED = Path("/home/bot/asm-cuda-719-repro/tw-3505-framed.bin")
PROGRESS = 0xFFFFFFFF
READY = 0xFFFFFFFB
PROTOCOL_ERROR = 0xFFFFFFFA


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


def main() -> int:
    framed = FRAMED.read_bytes()
    print(f"framed_bytes={len(framed)} tail={framed[-4:].hex()}", flush=True)
    env = os.environ.copy()
    env["ASM_MOE_V1"] = "0"
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    log_path = "/home/bot/asm-cuda-719-repro/worker-debug-3505.log"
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
        print(f"handshake version={version!r} context={context}", flush=True)
        started = time.time()
        write_u32(worker.stdin, 8)
        worker.stdin.write(framed)
        worker.stdin.flush()
        print(f"sent_prompt elapsed_ms={int((time.time()-started)*1000)}", flush=True)
        prompt = read_u32(worker.stdout)
        cached = read_u32(worker.stdout)
        print(f"prompt={prompt} cached={cached}", flush=True)
        tokens = read_exact(worker.stdout, prompt * 4)
        print(f"token_bytes={len(tokens)} elapsed_ms={int((time.time()-started)*1000)}", flush=True)
        grants = 0
        generated = 0
        while generated < 2 and grants < 40:
            write_u32(worker.stdin, 1)
            grants += 1
            frame = read_u32(worker.stdout)
            print(
                f"grant={grants} frame={frame:#x} elapsed_ms={int((time.time()-started)*1000)}",
                flush=True,
            )
            if frame == PROGRESS:
                continue
            if frame == READY:
                continue
            if frame in (PROTOCOL_ERROR, 0):
                break
            if frame > 65537:
                raise RuntimeError(f"unexpected frame {frame:#x}")
            payload = read_exact(worker.stdout, frame - 1)
            generated += 1
            print(f"token generated={generated} payload={payload!r}", flush=True)
        write_u32(worker.stdin, 0)
        end = read_u32(worker.stdout)
        print(f"cancel_frame={end:#x} generated={generated} grants={grants}", flush=True)
        worker.stdin.close()
        status = worker.wait(timeout=30)
        print(f"worker_exit={status}", flush=True)
        return 0 if generated else 1


if __name__ == "__main__":
    raise SystemExit(main())
