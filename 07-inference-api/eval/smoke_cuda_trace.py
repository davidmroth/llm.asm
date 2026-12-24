#!/usr/bin/env python3
"""Smoke-test the instrumented worker and require CUDA launch breadcrumbs."""
from __future__ import annotations

import os
import struct
import subprocess
import sys

WORKER = "/home/bot/asm-crash-safeguards/06a-qwen3.8-flash-next-cuda/build/flash-next-worker"
MODEL = "/data/models/flash.TFLbiB/flash-next.asmbin"
PLE = "/home/bot/models/flash-next.asmbin.ple.bin"
LOG = "/home/bot/asm-cuda-719-repro/smoke-cuda-trace.log"
PROGRESS = 0xFFFFFFFF
READY = 0xFFFFFFFB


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
    env = os.environ.copy()
    env["ASM_MOE_V1"] = "0"
    env["ASM_CUDA_TRACE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    with open(LOG, "wb") as log:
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

        write_u32(worker.stdin, 4)
        for token in range(16):
            write_u32(worker.stdin, (100 + token) | 0x80000000)
        write_u32(worker.stdin, 0)
        prompt = read_u32(worker.stdout)
        cached = read_u32(worker.stdout)
        read_exact(worker.stdout, prompt * 4)
        print(f"prompt={prompt} cached={cached}", flush=True)

        generated = 0
        while generated < 2:
            write_u32(worker.stdin, 1)
            frame = read_u32(worker.stdout)
            if frame in (PROGRESS, READY):
                continue
            if frame == 0:
                break
            if frame > 65537:
                raise RuntimeError(f"unexpected frame {frame:#x}")
            payload = read_exact(worker.stdout, frame - 1)
            generated += 1
            print(f"token={generated} payload={payload!r}", flush=True)
        write_u32(worker.stdin, 0)
        worker.stdin.close()
        status = worker.wait(timeout=30)
        print(f"worker_exit={status} generated={generated}", flush=True)

    trace = open(LOG, encoding="utf-8", errors="replace").read()
    if "CUDA ERROR" in trace or "CUDA CRASH" in trace:
        raise RuntimeError("instrumented worker reported a CUDA failure")
    if "[CUDA TRACE]" not in trace:
        raise RuntimeError("instrumented worker emitted no CUDA launch breadcrumbs")
    if "kernel=" in trace or "quant" in trace or "gemv" in trace or "rmsnorm" in trace:
        print("trace_ok", flush=True)
    else:
        # Kernel names vary; require at least a named launch line with grid=.
        if " grid=" not in trace:
            raise RuntimeError("CUDA breadcrumbs omitted launch geometry")
        print("trace_ok", flush=True)
    return 0 if status == 0 and generated == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
