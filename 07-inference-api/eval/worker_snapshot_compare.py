"""Compare Q4S3 workers on real tokens: cold prefill, cached follow-ups and restore.

Each trial runs one cold prompt, several cached follow-ups, then restores the
last checkpoint and replays the final follow-up. Workers that support delta
snapshots export only changed state; the harness rebuilds the full snapshot
and reports its digest so both formats can be compared byte for byte.
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from prefill_storage import PrefillStorage
from worker_decode_compare import CONTROL, PROGRESS, READY, TRACE, grant, read_exact, read_word, word
from worker_prefill_compare import GENERATED, continuation, read_metrics

SNAPSHOT = 2**32 - 2
DELTA_CAPABILITY = 1 << 29
UNRELATED_PROMPT = [1000 + index for index in range(300)]


class SnapshotMismatch(ValueError):
    """A snapshot stream or a comparison invariant failed."""


def boundary(length):
    return (length - 8) & ~255


@dataclass
class Layout:
    recurrent: int
    slices: list
    tail: int

    @property
    def size(self):
        return self.recurrent + sum(self.slices) + self.tail


@dataclass
class Snapshot:
    depth: int
    payload: bytes
    layout: Layout = None
    wire_bytes: int = 0


def read_layout(worker):
    recurrent, count = struct.unpack("<QI", read_exact(worker, 12))
    sizes = struct.unpack(f"<{count + 1}Q", read_exact(worker, 8 * (count + 1)))
    return Layout(recurrent, list(sizes[:-1]), sizes[-1])


def split_slices(payload, layout):
    view = memoryview(payload)
    offset = layout.recurrent
    parts = []
    for size in layout.slices:
        parts.append(view[offset:offset + size])
        offset += size
    return parts


def merge_delta(base, delta, layout):
    """Rebuild a full snapshot from a full base and one delta."""
    if base.layout.recurrent != layout.recurrent or len(base.layout.slices) != len(layout.slices):
        raise SnapshotMismatch("delta layout does not match its base")
    parts = [memoryview(delta)[:layout.recurrent]]
    for old, new in zip(split_slices(base.payload, base.layout), split_slices(delta, layout)):
        parts += [old, new]
    parts.append(memoryview(delta)[len(delta) - layout.tail:])
    merged = Layout(layout.recurrent, [a + b for a, b in zip(base.layout.slices, layout.slices)], layout.tail)
    return b"".join(parts), merged


def read_stream(worker):
    chunks = []
    while size := read_word(worker):
        chunks.append(read_exact(worker, size))
    return b"".join(chunks)


def write_stream(worker, payload):
    view = memoryview(payload)
    offset = 0
    while size := read_word(worker):
        if offset + size > len(payload):
            raise SnapshotMismatch("worker asked for more snapshot bytes than were saved")
        worker.stdin.write(view[offset:offset + size])
        worker.stdin.flush()
        offset += size
    if offset != len(payload):
        raise SnapshotMismatch(f"worker consumed {offset} of {len(payload)} snapshot bytes")


def capture(worker, delta_capable, base):
    depth = read_word(worker)
    if not delta_capable:
        payload = read_stream(worker)
        return Snapshot(depth, payload, None, len(payload))
    base_depth = base.depth if base else 0
    worker.stdin.write(word(base_depth))
    worker.stdin.flush()
    layout = read_layout(worker)
    payload = read_stream(worker)
    if len(payload) != layout.size:
        raise SnapshotMismatch(f"snapshot carried {len(payload)} bytes, layout promised {layout.size}")
    wire = len(payload)
    if base:
        payload, layout = merge_delta(base, payload, layout)
    return Snapshot(depth, payload, layout, wire)


def open_request(worker, ids, limit=GENERATED):
    segments = struct.pack(f"<{len(ids)}I", *(CONTROL | token for token in ids))
    worker.stdin.write(word(TRACE | limit) + segments + word(0))
    worker.stdin.flush()
    length, cached = read_word(worker), read_word(worker)
    if length != len(ids):
        raise SnapshotMismatch(f"worker accepted {length} of {len(ids)} tokens")
    read_exact(worker, 4 * length)
    return cached


def unrelated_prompt(length):
    """A prompt that shares no prefix with the chat.

    The worker rebuilds its expert cache whenever the prompt length changes
    its chunk size, so this keeps the length of the prompt that follows.
    """
    repeats = length // len(UNRELATED_PROMPT) + 1
    return (UNRELATED_PROMPT * repeats)[:length]


def forget_live_prefix(worker, length):
    """Drop the worker's in-GPU prefix so the next request must restore."""
    open_request(worker, unrelated_prompt(length))
    worker.stdin.write(word(0) + word(0) + word(0))
    worker.stdin.flush()
    drain_trailer(worker)


def drain_trailer(worker):
    for magic in (b"MOE1", b"EVC1"):
        if read_exact(worker, 4) != magic:
            raise SnapshotMismatch(f"missing {magic!r} trailer")
        read_exact(worker, read_word(worker))


def run_prefill(worker, delta_capable, base):
    snapshot = None
    capture_seconds = 0.0
    frame = grant(worker, 1)
    while frame in (PROGRESS, SNAPSHOT):
        if frame == SNAPSHOT:
            started = time.monotonic()
            snapshot = capture(worker, delta_capable, base)
            capture_seconds += time.monotonic() - started
            frame = read_word(worker)
        else:
            frame = grant(worker, 1)
    if frame != READY:
        raise SnapshotMismatch(f"unexpected prefill frame {frame:#x}")
    return snapshot, capture_seconds


def measure(worker, caps, ids, expected_cached, base=None, restore=None, storage=None):
    cached = open_request(worker, ids)
    started = time.monotonic()
    worker.stdin.write(word(0) + word(restore.depth if restore else 0))
    worker.stdin.flush()
    if restore:
        if cached:
            raise SnapshotMismatch("worker kept a live prefix before restore")
        write_stream(worker, restore.payload)
        cached = restore.depth
    if cached != expected_cached:
        raise SnapshotMismatch(f"expected {expected_cached} cached tokens, got {cached}")
    restore_seconds = time.monotonic() - started
    if storage:
        storage.begin()
    started = time.monotonic()
    snapshot, capture_seconds = run_prefill(worker, bool(caps & DELTA_CAPABILITY), base)
    seconds = time.monotonic() - started
    counters = storage.finish() if storage else {}
    started = time.monotonic()
    output = continuation(worker)
    decode_seconds = time.monotonic() - started
    row = dict(length=len(ids), cached=cached, seconds=seconds, capture_seconds=capture_seconds,
               restore_seconds=restore_seconds, decode_seconds=decode_seconds, output=output,
               tok_s=(len(ids) - cached - 1) / seconds, **read_metrics(worker, caps), **counters)
    if snapshot:
        row.update(snapshot_depth=snapshot.depth, snapshot_wire_bytes=snapshot.wire_bytes,
                   snapshot_sha256=hashlib.sha256(snapshot.payload).hexdigest())
    return row, snapshot


def trial_lengths(length, step, follow_ups):
    return [length + step * index for index in range(follow_ups + 1)]


def run_cases(worker, caps, tokens, lengths, storage, restores=1):
    previous = None
    for index, length in enumerate(lengths):
        cached = previous.depth if previous else 0
        row, snapshot = measure(worker, caps, tokens[:length], cached, base=previous, storage=storage)
        yield dict(case="cold" if index == 0 else f"followup-{index}", **row)
        if index < len(lengths) - 1:
            previous = snapshot
    for _ in range(restores):
        forget_live_prefix(worker, lengths[-1])
        row, _ = measure(worker, caps, tokens[:lengths[-1]], previous.depth,
                         base=previous, restore=previous, storage=storage)
        yield dict(case="restored", **row)


def trial(binary, model, ple, token_file, length, step, follow_ups, restores):
    raw = Path(token_file).read_bytes()
    tokens = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    lengths = trial_lengths(length, step, follow_ups)
    if lengths[-1] > len(tokens):
        raise SnapshotMismatch(f"need {lengths[-1]} tokens, {token_file} has {len(tokens)}")
    env = dict(os.environ, ASM_MOE_V1="1", ASM_MOE_EVICT_V1="1", ASM_SNAP_DELTA_V1="1")
    with subprocess.Popen([binary, model, ple, "Q4S3", "--dual-gpu"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            if read_exact(worker, 4) != b"Q4S3":
                raise SnapshotMismatch("expected a Q4S3 worker")
            caps = read_word(worker)
            for row in run_cases(worker, caps, tokens, lengths, PrefillStorage(worker.pid, model), restores):
                print(json.dumps(row), flush=True)
        except EOFError as error:
            try:
                status = worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                status = "still running"
            raise SnapshotMismatch(f"{error} (worker status {status})") from error
        finally:
            worker.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "ple", "token_file"):
        parser.add_argument(name)
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--step", type=int, default=1024)
    parser.add_argument("--follow-ups", type=int, default=3)
    parser.add_argument("--restores", type=int, default=1)
    trial(**vars(parser.parse_args()))
