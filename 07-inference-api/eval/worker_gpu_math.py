"""Try GPU math speedups on one loaded worker and the same long chat.

Commands are read one per line from stdin:
  run FEATURES [TOKENS] [K]     one reply; K>0 checks the top K scores
  profile FEATURES [EVERY]      per-kernel timing
  try BASE FEATURE [TOKENS]     base, base+feature, base+feature, base
  select BASE LIST [TOKENS]     try each feature in LIST on top of those kept
  pair A B [TOKENS]             A, B, B, A
  build NAME [TOKENS]           measure this binary with its default settings
FEATURES is a comma-separated list or "none".

With --compare FILE..., score `build` results gathered from several binaries.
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

from gpu_math_scores import compare_builds, compare_pairs, judge, rank_kernels, setting, summarize_report
from worker_decode_compare import SAMPLE, TOKEN, grant, read_exact, read_word, word
from worker_decode_timing import (CAPABILITY, TimingCheckFailed, ask, encode, open_request, read_reports,
                                  trim_to_turn)


def next_candidates(worker, k, digest):
    """Start one token and record its top-k scores. Returns the next frame."""
    if not k:
        return grant(worker, 1)
    if grant(worker, k + 1) != SAMPLE:
        raise TimingCheckFailed("missing candidates")
    digest.update(read_exact(worker, 8 * k))
    return grant(worker, 0)


def generate(worker, limit, k, digest):
    count = 0
    while count < limit:
        frame = next_candidates(worker, k, digest)
        count += 1
        if not frame:
            return count
        if frame != TOKEN:
            raise TimingCheckFailed(f"unexpected frame {frame:#x}")
        digest.update(read_exact(worker, 4))
        read_exact(worker, read_word(worker) - 1)
    worker.stdin.write(word(0))
    worker.stdin.flush()
    return count


def features_of(text):
    return [name for name in text.split(",") if name != "none"]


class Session:
    def __init__(self, worker, chat, folder, defaults=False):
        self.worker, self.prompt, self.folder = worker, encode(chat) + ask(0), Path(folder)
        self.defaults = defaults

    def run(self, features, tokens=400, k=1):
        if not self.defaults:
            (self.folder / "settings").write_text(setting(features_of(features)))
        started = time.monotonic()
        _, cached = open_request(self.worker, self.prompt, tokens, True)
        prefilled = time.monotonic()
        digest = hashlib.sha256()
        count = generate(self.worker, tokens, k, digest)
        seconds = time.monotonic() - prefilled
        report, _ = read_reports(self.worker, True, count)
        return dict(side=features, tokens=count, seconds=seconds, prefill_s=prefilled - started,
                    cached=cached, digest=digest.hexdigest(), **summarize_report(report))

    def profile(self, features, every=16, tokens=400):
        path = self.folder / "profile.jsonl"
        path.unlink(missing_ok=True)
        run = self.run(f"{features},profile={every}", tokens)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return dict(run=run, ranked=rank_kernels(rows), rows=rows)

    def pair_runs(self, a, b, tokens):
        return [self.run(side, tokens) for side in (a, b, b, a)]

    def attempt(self, base, feature, tokens=400):
        runs = self.pair_runs(base, ",".join([base, feature]), tokens)
        return dict(feature=feature, **judge(runs[::3], runs[1:3], feature), runs=runs)

    def select(self, base, candidates, tokens=300):
        kept, trials = features_of(base), []
        for feature in features_of(candidates):
            trial = self.attempt(",".join(kept) or "none", feature, tokens)
            print(json.dumps(dict(command=f"try {feature}", result=trial)), flush=True)
            trials.append({key: value for key, value in trial.items() if key != "runs"})
            if trial["keep"]:
                kept.append(feature)
        return dict(kept=kept, trials=trials)

    def build(self, name, warmup, tokens=1000):
        """Speed, top-8 scores and the argmax path of one binary."""
        timed = dict(self.run(name, tokens), cold_prefill_s=warmup["prefill_s"])
        timed["checks"] = [warmup["digest"], self.run(name, 64, 8)["digest"], self.run(name, 128, 0)["digest"]]
        return timed

    def pair(self, a, b, tokens=1500):
        runs = self.pair_runs(a, b, tokens)
        return dict(sides=compare_pairs(runs), runs=runs)


def execute(session, line, warmup=None):
    command, *args = line.split()
    if command == "build":
        return session.build(args[0], warmup, *map(int, args[1:]))
    handlers = {"run": session.run, "profile": session.profile, "try": session.attempt, "select": session.select, "pair": session.pair}
    if command not in handlers:
        raise ValueError(f"unknown command {command}")
    return handlers[command](*(int(a) if a.isdigit() else a for a in args))


def worker_env(folder, defaults):
    env = dict(os.environ, ASM_MOE_V1="1", ASM_MOE_EVICT_V1="1", ASM_DECODE_TIMING_V1="1",
               ASM_DECODE_SAMPLE_EVERY="4")
    if not defaults:
        env.update(ASM_GPU_MATH_FILE=str(folder / "settings"), ASM_KERNEL_PROFILE=str(folder / "profile.jsonl"))
    return env


def read_builds(paths):
    lines = [json.loads(line) for path in paths for line in Path(path).read_text().splitlines()]
    return [line["result"] for line in lines if line.get("command", "").startswith("build ")]


def main():
    if sys.argv[1:2] == ["--compare"]:
        print(json.dumps(compare_builds(read_builds(sys.argv[2:])), indent=1))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("binary", "model", "ple", "token_file", "folder"):
        parser.add_argument(name)
    parser.add_argument("--length", type=int, default=80000)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--defaults", action="store_true", help="keep the binary's default settings")
    args = parser.parse_args()
    raw = Path(args.token_file).read_bytes()
    chat = trim_to_turn(list(struct.unpack(f"<{len(raw) // 4}I", raw))[:args.length])
    folder = Path(args.folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([args.binary, args.model, args.ple, "Q4D3", "--dual-gpu"],
                          env=worker_env(folder, args.defaults),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            if read_exact(worker, 4) != b"Q4D3" or not read_word(worker) & CAPABILITY:
                raise TimingCheckFailed("worker does not support decode timing")
            session = Session(worker, chat, folder, args.defaults)
            warmup = session.run("none", args.warmup)
            print(json.dumps(dict(warmup=warmup)), flush=True)
            for line in sys.stdin:
                if line.strip():
                    result = execute(session, line, warmup)
                    print(json.dumps(dict(command=line.strip(), result=result)), flush=True)
        finally:
            worker.terminate()


if __name__ == "__main__":
    main()
