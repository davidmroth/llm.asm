"""Exercise real Q4W4 grants with the same tokens as --bench-prefill."""

import os
from pathlib import Path
import struct
import subprocess
import sys


def request(length):
    # Disable prefix reuse so every request must consume its full prompt.
    tokens = [0x80000000 | (100 + i % 1000) for i in range(length)]
    words = [0x80000001, *tokens, 0, 1, 1]
    return struct.pack(f"<{len(words)}I", *words)


def check_grants(worker, model, ple):
    lengths = (4096, 8192, 4096)
    completed = subprocess.run(
        [worker, model, ple, "--dual-gpu"],
        input=b"".join(request(length) for length in lengths),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "ASM_MOE_V1": "0"},
        timeout=600,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"Worker exited {completed.returncode}: {completed.stderr.decode(errors='replace')}"
        )
    chunks = [
        line.split(":", 1)[1].strip()
        for line in completed.stderr.decode().splitlines()
        if line.startswith("Prefill chunk")
    ]
    if chunks != ["4096", "8192", "4096"]:
        raise AssertionError(f"Worker chunk sizes were {chunks}, expected 4096, 8192, 4096")
    # Each request must report length, zero reuse, ready-to-write after the
    # last prompt chunk, then a stop frame on the first decode grant.
    expected = b"Q4W4" + struct.pack("<I", 524288)
    for length in lengths:
        expected += struct.pack("<4I", length, 0, 0xfffffffb, 0)
    if completed.stdout != expected:
        raise AssertionError(f"Unexpected worker grant frames: {completed.stdout[:64].hex()}")
    print("Q4W4: 4096, 8192, 4096 each consumed in one grant with zero reuse")


if __name__ == "__main__":
    check_grants(*(Path(arg) for arg in sys.argv[1:]))
