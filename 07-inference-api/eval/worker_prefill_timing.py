"""Measure prefill timing and try prefill speedups on one loaded worker.

Commands are read one per line from stdin:
  run FEATURES [LENGTH] [AFTER]       read LENGTH tokens after AFTER cached ones
  overhead [LENGTH] [AFTER]           timing off, on, on, off
  profile FEATURES [LENGTH]           per-kernel timing
  try BASE FEATURE [LENGTH] [AFTER]   base, base+feature, base+feature, base
  pair A B [LENGTH] [AFTER]           A, B, B, A
FEATURES is a comma-separated list or "none".
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

from gpu_math_scores import ScoreError, setting
from prefill_scores import (PAYLOAD_BYTES, compare_sides, decode_prefill, judge_overhead, judge_speedup,
                            rank_prefill_kernels, scaled_gpu_ms, summarize)
from worker_decode_compare import CONTROL, PROGRESS, READY, TRACE, grant, read_exact, read_word, word
from worker_decode_timing import ORDER, SKIP_TIMING, encode
from worker_decode_timing import PAYLOAD_BYTES as DECODE_BYTES
from worker_gpu_math import features_of, generate
from worker_prefill_compare import read_metrics, read_trailer
from worker_snapshot_compare import boundary, unrelated_prompt

CAPABILITY = 1 << 27
PRESERVE = 1 << 29
CHECKED_TOKENS, CANDIDATES = 8, 8


def send_prompt(worker, ids, flags):
    worker.stdin.write(word(flags | TRACE | CHECKED_TOKENS) + encode(ids) + word(0))
    worker.stdin.flush()
    length = read_word(worker)
    if length != len(ids):
        raise ScoreError(f"worker accepted {length} of {len(ids)} tokens")
    cached = read_word(worker)
    read_exact(worker, 4 * length)
    return cached


def read_prompt(worker):
    started = time.monotonic()
    frame = grant(worker, 1)
    while frame == PROGRESS:
        frame = grant(worker, 1)
    if frame != READY:
        raise ScoreError(f"unexpected prefill frame {frame:#x}")
    return time.monotonic() - started


def read_trailers(worker, capabilities, expected):
    read_trailer(worker, b"DEC1", DECODE_BYTES)
    report = decode_prefill(read_trailer(worker, b"PRE1", PAYLOAD_BYTES))
    if report["tokens"] != expected:
        raise ScoreError(f"timed {report['tokens']} tokens, expected {expected}")
    return report, read_metrics(worker, capabilities)


def cancel(worker):
    worker.stdin.write(word(0))
    worker.stdin.flush()
    for magic in (b"DEC1", b"PRE1", b"MOE1", b"EVC1"):
        if read_exact(worker, 4) != magic:
            raise ScoreError(f"missing {magic!r} trailer")
        read_exact(worker, read_word(worker))


class Session:
    def __init__(self, worker, capabilities, tokens, folder):
        self.worker, self.capabilities, self.tokens = worker, capabilities, tokens
        self.folder = Path(folder)
        self.prefix = 0

    def configure(self, features):
        (self.folder / "settings").write_text(setting(features_of(features)))

    def prepare(self, after, length):
        """Leave exactly `after` tokens cached, so every run reads the same span."""
        if after and self.prefix == after:
            return
        send_prompt(self.worker, unrelated_prompt(length), SKIP_TIMING)
        cancel(self.worker)
        self.prefix = 0
        if not after:
            return
        if after != boundary(after + 8):
            raise ScoreError("AFTER must be a multiple of 256")
        self.configure("none")
        send_prompt(self.worker, self.tokens[:after + 8], SKIP_TIMING)
        read_prompt(self.worker)
        cancel(self.worker)
        self.prefix = after

    def run(self, features, length=32768, after=0, timed=True):
        ids = self.tokens[:after + length]
        if len(ids) < after + length:
            raise ScoreError(f"the chat has only {len(self.tokens)} tokens")
        self.prepare(after, len(ids))
        self.configure(features)
        cached = send_prompt(self.worker, ids, (PRESERVE if after else 0) | (0 if timed else SKIP_TIMING))
        if cached != after:
            raise ScoreError(f"expected {after} cached tokens, got {cached}")
        seconds = read_prompt(self.worker)
        digest = hashlib.sha256()
        generate(self.worker, CHECKED_TOKENS, CANDIDATES, digest)
        read = len(ids) - cached - 1
        report, experts = read_trailers(self.worker, self.capabilities, read if timed else 0)
        row = dict(side=features, timed=timed, tokens=read, seconds=seconds, tok_s=read / seconds,
                   digest=digest.hexdigest(), experts=experts)
        if timed:
            spans = scaled_gpu_ms(report)
            row.update(report=report, summary=summarize([report]), spans=spans, gpu_ms=sum(spans.values()))
        return row

    def overhead(self, length=32768, after=0):
        self.run("none", length, after)
        runs = [self.run("none", length, after, timed) for timed in ORDER]
        return dict(**judge_overhead(runs), runs=runs)

    def profile(self, features, length=65536):
        path = self.folder / "profile.jsonl"
        path.unlink(missing_ok=True)
        run = self.run(f"{features},profile=1", length)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return dict(run=run, ranked=rank_prefill_kernels(rows), rows=rows)

    def pair_runs(self, a, b, length, after):
        self.run(a, length, after)
        return [self.run(side, length, after) for side in (a, b, b, a)]

    def attempt(self, base, feature, length=32768, after=0):
        runs = self.pair_runs(base, ",".join([base, feature]), length, after)
        return dict(feature=feature, **judge_speedup(runs[::3], runs[1:3]), runs=runs)

    def pair(self, a, b, length=32768, after=0):
        runs = self.pair_runs(a, b, length, after)
        return dict(sides=compare_sides(runs), runs=runs)


def execute(session, line):
    command, *args = line.split()
    handlers = {"run": session.run, "overhead": session.overhead, "profile": session.profile,
                "try": session.attempt, "pair": session.pair}
    if command not in handlers:
        raise ValueError(f"unknown command {command}")
    return handlers[command](*(int(a) if a.isdigit() else a for a in args))


def worker_env(folder):
    env = dict(os.environ, ASM_MOE_V1="1", ASM_MOE_EVICT_V1="1", ASM_DECODE_TIMING_V1="1",
               ASM_PREFILL_TIMING_V1="1", ASM_PREFILL_MATH_FILE=str(folder / "settings"),
               ASM_PREFILL_PROFILE=str(folder / "profile.jsonl"))
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("binary", "model", "ple", "token_file", "folder"):
        parser.add_argument(name)
    args = parser.parse_args()
    raw = Path(args.token_file).read_bytes()
    tokens = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    folder = Path(args.folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([args.binary, args.model, args.ple, "Q4D3", "--dual-gpu"], env=worker_env(folder),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            if read_exact(worker, 4) != b"Q4D3":
                raise ScoreError("expected Q4D3")
            capabilities = read_word(worker)
            if not capabilities & CAPABILITY or not capabilities & CONTROL:
                raise ScoreError("worker does not support prefill timing")
            session = Session(worker, capabilities, tokens, folder)
            print(json.dumps(dict(ready=True)), flush=True)
            for line in sys.stdin:
                if line.strip():
                    print(json.dumps(dict(command=line.strip(), result=execute(session, line))), flush=True)
        finally:
            worker.terminate()


if __name__ == "__main__":
    main()
