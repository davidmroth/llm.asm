"""Compare actual Q4D3 workers on identical prompts, token IDs and top-k scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

TRACE = 1 << 28
CONTROL = 1 << 31
PROGRESS, READY, TOKEN, SAMPLE = (2**32 - n for n in (1, 5, 4, 3))


def word(value):
    return struct.pack("<I", value)


def text(segment):
    encoded = segment.encode()
    return word(len(encoded)) + encoded


def prompt(message):
    start = word(CONTROL | 248045)
    return b"".join((start, text("user\n" + message), word(CONTROL | 248046),
                     text("\n"), start, text("assistant\n"), word(CONTROL | 248068),
                     text("\n"), word(0)))


def read_exact(worker, n):
    payload = worker.stdout.read(n)
    if len(payload) != n:
        raise EOFError(f"worker closed during frame: {len(payload)}/{n} bytes")
    return payload


def read_word(worker):
    return struct.unpack("<I", read_exact(worker, 4))[0]


def grant(worker, value):
    worker.stdin.write(word(value))
    worker.stdin.flush()
    return read_word(worker)


def prefill(worker, message, limit):
    worker.stdin.write(word(limit | TRACE) + prompt(message))
    worker.stdin.flush()
    length, cached = read_word(worker), read_word(worker)
    if not length or cached > length:
        raise ValueError(f"invalid prompt: length={length} cached={cached}")
    encoded = read_exact(worker, length * 4)
    frame = grant(worker, 1)
    while frame == PROGRESS:
        frame = grant(worker, 1)
    if frame != READY:
        raise ValueError(f"expected ready, received {frame:#x}")
    return cached, hashlib.sha256(encoded)


def generate(worker, message, limit, k):
    cached, digest = prefill(worker, message, limit)
    start = time.monotonic()
    count = 0
    for index in range(limit):
        frame = grant(worker, k + 1)
        if k:
            if frame != SAMPLE:
                raise ValueError(f"missing top-{k} candidates at {index}")
            digest.update(read_exact(worker, 8 * k))
            frame = grant(worker, index % min(k, 2))
        if frame == 0:
            break
        if frame != TOKEN:
            raise ValueError(f"expected token trace, received {frame:#x}")
        digest.update(read_exact(worker, 4))
        size = read_word(worker)
        if not 1 <= size <= 65537:
            raise ValueError(f"invalid token frame {size}")
        digest.update(word(size) + read_exact(worker, size - 1))
        count += 1
    else:
        worker.stdin.write(word(0))
        worker.stdin.flush()
    elapsed = time.monotonic() - start
    if count < min(limit, 32):
        raise ValueError(f"too few decode tokens: {count}")
    return dict(cached=cached, tokens=count, digest=digest.hexdigest(), seconds=elapsed)


def trial(binary, model, ple):
    context = "A payment service uses idempotency keys and retries. " * 40
    question = "Explain a duplicate payment with a timeline and design a safe retry protocol."
    code = "Write a Python implementation of a bounded LRU cache with an expiry time and unit tests."
    with subprocess.Popen([binary, model, ple, "Q4D3", "--dual-gpu"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, env=dict(os.environ, ASM_MOE_V1="0")) as worker:
        try:
            if read_exact(worker, 4) != b"Q4D3" or read_word(worker) < 1024:
                raise ValueError("invalid worker handshake")
            results = [generate(worker, context + question, 192, 0),
                       generate(worker, context + question, 192, 0),
                       generate(worker, code, 128, 0),
                       generate(worker, code, 24, 8)]
            if not results[1]["cached"] or results[2]["cached"]:
                raise ValueError("did not exercise prefix reuse and reset")
            return results
        finally:
            worker.terminate()


def compare(reference, candidate):
    if len(reference) != len(candidate) or not reference:
        raise ValueError("incomplete trial")
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
        for field in ("cached", "tokens", "digest"):
            if expected[field] != actual[field]:
                raise ValueError(f"prompt {index} differs in {field}")


def paired_rates(trials):
    """Score reversed pairs, excluding the separate top-k parity request."""
    if [trial["worker"] for trial in trials] != ["live", "candidate", "candidate", "live"]:
        raise ValueError("expected two reversed worker pairs")
    rates = {"live": [], "candidate": []}
    for trial in trials:
        rows = trial["results"]
        if len(rows) != 4 or any(row["seconds"] <= 0 or row["tokens"] <= 0 for row in rows):
            raise ValueError("invalid worker measurements")
        compare(trials[0]["results"], rows)
        elapsed = sum(row["seconds"] for row in rows[:3])
        rates[trial["worker"]].append(sum(row["tokens"] for row in rows[:3]) / elapsed)
    return rates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("ple", type=Path)
    args = parser.parse_args()
    print(json.dumps(trial(args.worker, args.model, args.ple)))
