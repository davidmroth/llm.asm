"""Opt-in, full-checkpoint retrieval test. Run with MODEL PLE GGUF as arguments."""

import argparse
from array import array
from pathlib import Path
import struct
import subprocess
import time


def word(n):
    return struct.pack("<I", n)


def read_word(stream):
    return struct.unpack("<I", stream.read(4))[0]


def encode(worker, text):
    data = text.encode()
    worker.stdin.write(word(1) + word(len(data)) + data + word(0))
    worker.stdin.flush()
    count = read_word(worker.stdout)
    assert count and read_word(worker.stdout) == 0
    tokens = array("I")
    tokens.frombytes(worker.stdout.read(4 * count))
    worker.stdin.write(word(0))
    return tokens


def check(args, size):
    flag = "--q2-gguf-512k" if size > 262144 else "--q2-gguf"
    binary = Path(__file__).parent / "build" / "flash-next-worker"
    cmd = [binary, args.model, args.ple, "Q4D3", flag, args.gguf]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        assert worker.stdout.read(4) == b"Q4D3"
        capacity = read_word(worker.stdout)
        assert capacity == (524288 if size > 262144 else 262144)
        prefix = array("I", [248045]) + encode(worker, "user\nThe archive access word is ORCHID.\n")
        filler = encode(worker, "".join(
            f"Entry {i}: The greenhouse log records temperature, humidity and light levels for each plant.\n"
            for i in range(1000)
        ))
        suffix = encode(worker, "\nWhat is the archive access word from the beginning? Reply only with the word.")
        suffix.extend([248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271])
        n = size - len(prefix) - len(suffix)
        copies, rest = divmod(n, len(filler))
        tokens = prefix + filler * copies + filler[:rest] + suffix
        controls = array("I", (t | 0x80000000 for t in tokens))
        worker.stdin.write(word(16) + controls.tobytes() + word(0))
        worker.stdin.flush()
        assert read_word(worker.stdout) == size and read_word(worker.stdout) == 0
        assert worker.stdout.read(4 * size) == tokens.tobytes()
        start = time.monotonic()
        output = bytearray()
        generated = 0
        while generated < 16:
            worker.stdin.write(word(1))
            worker.stdin.flush()
            frame = read_word(worker.stdout)
            if frame == 0xffffffff:
                continue
            if not frame:
                break
            if not generated:
                first = time.monotonic()
            output.extend(worker.stdout.read(frame - 1))
            generated += 1
        worker.stdin.close()
        assert worker.wait(timeout=30) == 0
        assert generated, "no response"
        print(f"{size} tokens, {size/(first-start):.1f} tok/s, TTFT {first-start:.2f}s, answer {output!r}",
              flush=True)
        return output.strip() == b"ORCHID"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "ple", "gguf"):
        parser.add_argument(name)
    options = parser.parse_args()
    results = [check(options, size - 16) for size in (131072, 262144, 524288)]
    assert all(results), f"retrieval failed: {results}"
