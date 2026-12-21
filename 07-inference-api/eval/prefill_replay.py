"""Time Q4D3 prompt processing separately from generation on an idle GPU host."""

import argparse
import hashlib
import json
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from harness.worker_parity import encode_frame_stream, encode_limit_word

TRACE_LIMIT = 96


class ReplayError(ValueError):
    """The worker protocol or a parity invariant failed."""


class Worker:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        if self.read(4) != b"Q4D3" or self.word() != 524288:
            raise ReplayError("expected the 524288-token Q4D3 worker")

    def read(self, size):
        block = self.reader.read(size)
        if len(block) != size:
            raise ReplayError(f"worker stopped: expected {size} bytes, got {len(block)}")
        return block

    def word(self):
        return struct.unpack("<i", self.read(4))[0]

    def write(self, word, frames=b""):
        self.writer.write(struct.pack("<I", word) + frames)
        self.writer.flush()

    def send(self, word, frames=b""):
        self.write(word, frames)
        return self.word()

    def discover(self, frames, *, cache):
        size = self.send(encode_limit_word(TRACE_LIMIT, cache=cache, trace_tokens=True), frames)
        cached = self.word()
        if not 0 <= cached < size <= 524288 - TRACE_LIMIT:
            raise ReplayError(f"unexpected prompt length {size} or cache count {cached}")
        return struct.unpack(f"<{size}I", self.read(4 * size)), cached

    def tokenize(self, text):
        tokens, _ = self.discover(encode_frame_stream([("text", text)]), cache=False)
        # Cancelling a grant returns directly to the request loop, without a frame.
        self.write(0)
        return tokens

    def run(self, tokens, cached):
        frames = encode_frame_stream(("token", token) for token in tokens)
        actual, reused = self.discover(frames, cache=True)
        if actual != tokens or reused != cached:
            raise ReplayError(f"input mismatch: reused {reused}, expected {cached}")
        started = perf_counter()
        progress = []
        frame = self.send(1)
        while frame == -1:
            progress.append(perf_counter() - started)
            frame = self.send(1)
        if not progress:
            raise ReplayError("no prefill progress")
        output = self.collect_trace(frame)
        return dict(prompt=len(tokens), cached=cached, input_hash=hashlib.sha256(frames).hexdigest(),
                    seconds=progress[-1],
                    tokens_per_second=(len(tokens) - cached - 1) / progress[-1],
                    progress=progress, output=output)

    def collect_trace(self, frame):
        output = []
        while frame == -4:
            token, length = self.word(), self.word()
            if token < 0 or not 1 <= length <= 4194305:
                raise ReplayError(f"invalid trace {token}, frame size {length}")
            self.read(length - 1)
            output.append(token)
            if len(output) == TRACE_LIMIT:
                # At the limit the worker requires a zero grant, with no reply.
                self.write(0)
                return output
            frame = self.send(1)
        if frame != 0 or not output:
            raise ReplayError(f"missing generation or unexpected frame {frame}")
        return output


@contextmanager
def open_worker(args):
    command = [args.worker, args.model, args.ple, "Q4D3", "--dual-gpu"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield Worker(process.stdout, process.stdin)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def workloads(source, instruction):
    """Different leading tokens force fresh history; only follow-ups share a prefix."""
    if len(source) < 88800:
        raise ReplayError("supply at least 88,800 tokens of representative source text")
    prefix = (248045, 846, 198)
    suffix = instruction + (248046, 198, 248045, 74455, 198)
    for offset, size in enumerate((4096, 36419, 80003)):
        start = offset * 1024
        body = source[start:start + size - len(prefix) - len(suffix)]
        prompt = prefix + body + suffix
        yield f"fresh-{size}", prompt, 0
        if size != 4096:
            continuation = (248046, 198) + prefix
            extra = 8552 - len(continuation) - len(suffix)
            following = continuation + source[size:size + extra] + suffix
            yield f"followup-{size}", prompt + following, (size - 8) & -256


def check_parity(reference, sample):
    for field in ("prompt", "cached", "input_hash", "output"):
        if reference[field] != sample[field]:
            raise ReplayError(f"{sample['case']}: {field} differs from reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "model", "ple", "corpus"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference", type=Path, help="baseline JSON lines from this replay")
    args = parser.parse_args()
    reference = {}
    if args.reference:
        rows = map(json.loads, args.reference.read_text().splitlines())
        reference = {row["case"]: row for row in rows}
    with open_worker(args) as worker:
        source = worker.tokenize(args.corpus.read_text())
        instruction = worker.tokenize("\nSummarize this source code and describe two specific tests for it.")
        for name, tokens, cached in workloads(source, instruction):
            sample = dict(case=name, **worker.run(tokens, cached))
            print(json.dumps(sample), flush=True)
            if args.reference:
                check_parity(reference[name], sample)


if __name__ == "__main__":
    main()
