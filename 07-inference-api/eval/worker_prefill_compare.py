"""Measure Q4D3 cold prefill and a cached follow-up, checking exact continuation IDs."""
import argparse
import json
import os
import struct
import subprocess
import time

from prefill_storage import PrefillStorage
from worker_decode_compare import CONTROL, PROGRESS, READY, SAMPLE, TOKEN, TRACE, grant, read_exact, read_word, word

CARD = struct.Struct("<10Q")
KEYS = 48 * 512
GENERATED = 16


def prompt_ids(length):
    # Match the CLI's deterministic synthetic workload, including a reusable prefix.
    return [100 + index % 1000 for index in range(length)]


def read_trailer(worker, magic, length):
    if read_exact(worker, 4) != magic or read_word(worker) != length:
        raise ValueError(f"missing or invalid {magic!r} telemetry")
    return read_exact(worker, length)


def read_metrics(worker, capabilities):
    payload = read_trailer(worker, b"MOE1", 4 * CARD.size + 4 * KEYS)
    cards = [CARD.unpack_from(payload, index * CARD.size) for index in range(2)]
    drive, staging, upload, math, wait, picks, hits, uploads, size, faults = map(sum, zip(*cards))
    if not picks or hits > picks:
        raise ValueError(f"invalid prefill route counts: {hits}/{picks}")
    metrics = dict(uploads=uploads, upload_bytes=size, hit_rate=hits / picks, faults=faults,
                   drive_ns=drive, staging_ns=staging, upload_ns=upload, math_ns=math, wait_ns=wait)
    if capabilities & (1 << 30):
        churn = read_trailer(worker, b"EVC1", 4 * KEYS)
        metrics["request_evictions"] = sum(struct.unpack(f"<{KEYS}I", churn))
    return metrics


def continuation(worker):
    ids = []
    for _ in range(GENERATED):
        # EOS has no token trace; request the greedy ID before selection so
        # two differing stop tokens can never compare equal as empty replies.
        if grant(worker, 2) != SAMPLE:
            raise ValueError("missing greedy candidate")
        _, selected = struct.unpack("<fI", read_exact(worker, 8))
        ids.append(selected)
        frame = grant(worker, 0)
        if not frame:
            break
        if frame != TOKEN:
            raise ValueError(f"invalid trace frame {frame:#x}")
        if read_word(worker) != selected:
            raise ValueError("selected token differs from trace")
        size = read_word(worker)
        if not 1 <= size <= 65537:
            raise ValueError(f"invalid token frame {size}")
        read_exact(worker, size - 1)
    else:
        worker.stdin.write(word(0))
        worker.stdin.flush()
    return ids


def measure(worker, capabilities, length, expected_cached, storage=None):
    ids = prompt_ids(length)
    segments = b"".join(word(CONTROL | token) for token in ids)
    worker.stdin.write(word(TRACE | GENERATED) + segments + word(0))
    worker.stdin.flush()
    actual, cached = read_word(worker), read_word(worker)
    if (actual, cached) != (length, expected_cached):
        raise ValueError(f"expected length/cache {length}/{expected_cached}, got {actual}/{cached}")
    if read_exact(worker, 4 * length) != struct.pack(f"<{length}I", *ids):
        raise ValueError("prompt token mismatch")
    if storage:
        storage.begin()
    start = time.monotonic()
    grants = 1
    frame = grant(worker, 1)
    while frame == PROGRESS:
        grants += 1
        frame = grant(worker, 1)
    seconds = time.monotonic() - start
    if frame != READY:
        raise ValueError(f"invalid prefill frame {frame:#x}")
    counters = storage.finish() if storage else {}
    output = continuation(worker)
    metrics = read_metrics(worker, capabilities)
    return dict(length=length, cached=cached, seconds=seconds, grants=grants, output=output,
                tok_s=(length - cached - 1) / seconds, **metrics, **counters)


def request_lengths(length, follow_ups):
    """Each request can reuse only the preceding request's complete checkpoint."""
    yield length, 0
    for _ in range(follow_ups):
        cached = (length - 8) & ~255
        length += 768
        yield length, cached


def trial(binary, model, ple, length, follow_ups=1, storage=False):
    env = dict(os.environ, ASM_MOE_V1="1", ASM_MOE_EVICT_V1="1")
    with subprocess.Popen([binary, model, ple, "Q4D3", "--dual-gpu"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            if read_exact(worker, 4) != b"Q4D3":
                raise ValueError("expected Q4D3")
            caps = read_word(worker)
            requests = list(request_lengths(length, follow_ups))
            if not caps & CONTROL or (caps & 0x3fffffff) < requests[-1][0] + GENERATED:
                raise ValueError(f"worker lacks telemetry or context: {caps:#x}")
            probe = PrefillStorage(worker.pid, model) if storage else None
            for tokens, cached in requests:
                print(json.dumps(measure(worker, caps, tokens, cached, probe)), flush=True)
        finally:
            worker.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("ple")
    parser.add_argument("length", type=int, choices=(4096, 16384, 32768, 65536))
    parser.add_argument("--follow-ups", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--storage", action="store_true",
                        help="Sample Linux file residency and prefill-only worker read bytes")
    trial(**vars(parser.parse_args()))
