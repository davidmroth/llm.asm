#!/usr/bin/env python3
"""Measure flash-next-vision peak GPU memory at the live 1,440×1,440 cap.

The encoder must run on an idle GPU 1. Peak is the highest sampled used
memory on that card, including the CUDA context, weights, and scratch.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path

LIVE_WIDTH = 1440
LIVE_HEIGHT = 1440
LIVE_PIXELS = LIVE_WIDTH * LIVE_HEIGHT
HIDDEN = 2560
GPU1_UUID = "GPU-6e7ec59e-01b0-3106-3ad4-ee09c06f586e"
IDLE_USED_MIB = 2048


def parse_used_mib(text: str) -> list[int]:
    values = [int(line.strip()) for line in text.splitlines() if line.strip()]
    if not values:
        raise ValueError("nvidia-smi returned no GPU memory samples")
    return values


def gpu_used_mib(index: int) -> int:
    text = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={index}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return parse_used_mib(text)[0]


def require_idle_gpus() -> None:
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    used = parse_used_mib(text)
    if max(used) >= IDLE_USED_MIB:
        raise SystemExit(
            f"GPUs are not idle ({used} MiB used); pause the text worker first"
        )


def live_frame() -> bytes:
    rgb = bytes(LIVE_PIXELS * 3)
    return struct.pack("<II", LIVE_WIDTH, LIVE_HEIGHT) + rgb


def expected_output_bytes() -> int:
    groups = LIVE_PIXELS // 1024
    return groups * HIDDEN * 2


class PeakSampler:
    def __init__(self, gpu_index: int) -> None:
        self.gpu_index = gpu_index
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.peak_mib = gpu_used_mib(self.gpu_index)
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=2)
        self.peak_mib = max(self.peak_mib, gpu_used_mib(self.gpu_index))
        return self.peak_mib

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            self.peak_mib = max(self.peak_mib, gpu_used_mib(self.gpu_index))


def measure(encoder: Path, weights: Path, gpu_index: int) -> dict[str, int]:
    require_idle_gpus()
    baseline = gpu_used_mib(gpu_index)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU1_UUID
    sampler = PeakSampler(gpu_index)
    sampler.start()
    process = subprocess.Popen(
        [str(encoder), str(weights)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.write(live_frame())
        process.stdin.close()
        output = process.stdout.read()
        status = process.wait(timeout=180)
    except Exception:
        process.kill()
        process.wait(timeout=10)
        raise
    peak = sampler.stop()
    if status != 0:
        error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        raise SystemExit(f"encoder exited {status}: {error}")
    if len(output) != expected_output_bytes():
        raise SystemExit(
            f"encoder wrote {len(output)} bytes, expected {expected_output_bytes()}"
        )
    return {
        "baseline_mib": baseline,
        "peak_mib": peak,
        "encoder_mib": peak - baseline,
        "width": LIVE_WIDTH,
        "height": LIVE_HEIGHT,
        "pixels": LIVE_PIXELS,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoder",
        default="/home/bot/.local/llm-api/releases/scorecard-live/flash-next-vision",
    )
    parser.add_argument(
        "--weights",
        default="/home/bot/models/flash-next.asmbin.vision.bin",
    )
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    result = measure(Path(args.encoder), Path(args.weights), args.gpu)
    for key, value in result.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
