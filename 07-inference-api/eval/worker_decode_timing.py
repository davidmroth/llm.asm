"""Measure decode timing overhead and collect a breakdown on a long real chat.

One worker reads the chat once, warms up, then replays the same replies with
timing off, on, on, off. Output must match exactly across every pass.
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import time
from pathlib import Path

from worker_decode_compare import CONTROL, PROGRESS, READY, SAMPLE, TOKEN, TRACE, grant, read_exact, read_word, text, word
from worker_prefill_compare import CARD, KEYS, read_trailer

CAPABILITY = 1 << 28
SKIP_TIMING = 1 << 27
IM_START, IM_END, THINK = 248045, 248046, 248068
GROUPS = ("input", "launch", "gpu_wait", "experts", "readahead", "switch", "select", "api", "other")
GPU_WORK = ("linear_attention", "full_attention", "routing", "experts", "shared_expert")
HEADER = struct.Struct("<6Q")
TIMED_CARD = struct.Struct(f"<{len(GROUPS) + len(GPU_WORK) + 1}Q")
PAYLOAD_BYTES = HEADER.size + 2 * TIMED_CARD.size
ORDER = (False, True, True, False)
MAX_OVERHEAD = 0.02
MAX_TURNS = 12


class TimingCheckFailed(ValueError):
    """The worker broke the timing contract or changed its output."""


def decode_report(payload):
    """Decode DEC1 into the shape stored in request history."""
    tokens, total, disk, measured, sampled, every = HEADER.unpack_from(payload)
    cards = []
    for index in range(2):
        values = TIMED_CARD.unpack_from(payload, HEADER.size + index * TIMED_CARD.size)
        cards.append(dict(groups_ns=dict(zip(GROUPS, values)),
                          gpu_ns=dict(zip(GPU_WORK, values[len(GROUPS):])),
                          expert_capacity=values[-1]))
    if sum(sum(card["groups_ns"].values()) for card in cards) != total:
        raise TimingCheckFailed("timing groups do not add up to the total")
    return dict(tokens=tokens, total_ns=total, disk_read_bytes=disk if measured else None,
                sampled_tokens=sampled, sample_every=every, cards=cards)


def decode_experts(payload):
    experts = []
    for index in (2, 3):
        values = CARD.unpack_from(payload, index * CARD.size)
        experts.append(dict(stages=list(values[:5]), picks=values[5], cached_picks=values[6],
                            uploads=values[7], bytes=values[8], faults=values[9]))
    return experts


def encode(ids):
    return struct.pack(f"<{len(ids)}I", *(CONTROL | token for token in ids))


def trim_to_turn(ids):
    """Cut the chat just before its last turn so a new turn can follow."""
    for index in range(len(ids) - 1, 0, -1):
        if ids[index] == IM_START:
            return ids[:index]
    raise TimingCheckFailed("token file has no chat turns")


def ask(turn):
    request = ("Ignore any earlier formatting limits. Write a very long, detailed walkthrough "
               f"(part {turn + 1}) of everything discussed in this conversation, at least 3,000 words. "
               "Do not call tools.")
    return b"".join((word(CONTROL | IM_START), text(f"user\n{request}"), word(CONTROL | IM_END), text("\n"),
                     word(CONTROL | IM_START), text("assistant\n"), word(CONTROL | THINK), text("\n"), word(0)))


def open_request(worker, segments, limit, timed):
    flags = TRACE | (0 if timed else SKIP_TIMING)
    worker.stdin.write(word(flags | limit) + segments)
    worker.stdin.flush()
    length = read_word(worker)
    if not length:
        raise TimingCheckFailed("worker rejected the prompt")
    cached = read_word(worker)
    prompt = list(struct.unpack(f"<{length}I", read_exact(worker, 4 * length)))
    frame = grant(worker, 1)
    while frame == PROGRESS:
        frame = grant(worker, 1)
    if frame != READY:
        raise TimingCheckFailed(f"unexpected prefill frame {frame:#x}")
    return prompt, cached


def generate(worker, limit):
    """Greedy decoding through the sampling path the API uses."""
    ids = []
    for _ in range(limit):
        if grant(worker, 2) != SAMPLE:
            raise TimingCheckFailed("missing greedy candidate")
        _, selected = struct.unpack("<fI", read_exact(worker, 8))
        ids.append(selected)
        frame = grant(worker, 0)
        if not frame:
            return ids, True
        if frame != TOKEN or read_word(worker) != selected:
            raise TimingCheckFailed("selected token differs from trace")
        read_exact(worker, read_word(worker) - 1)
    worker.stdin.write(word(0))
    worker.stdin.flush()
    return ids, False


def read_reports(worker, timed, generated):
    report = decode_report(read_trailer(worker, b"DEC1", PAYLOAD_BYTES))
    experts = decode_experts(read_trailer(worker, b"MOE1", 4 * CARD.size + 4 * KEYS))
    read_trailer(worker, b"EVC1", 4 * KEYS)
    expected = generated if timed else 0
    if report["tokens"] != expected:
        raise TimingCheckFailed(f"timed {report['tokens']} tokens, expected {expected}")
    return report, experts


def run_pass(worker, chat, budget, timed):
    history, output, rows, seconds = list(chat), [], [], 0.0
    for turn in range(MAX_TURNS):
        limit = budget - len(output)
        if limit <= 0:
            break
        prompt, cached = open_request(worker, encode(history) + ask(turn), limit, timed)
        started = time.monotonic()
        ids, stopped = generate(worker, limit)
        seconds += time.monotonic() - started
        report, experts = read_reports(worker, timed, len(ids))
        output += ids
        rows.append(dict(prompt=len(prompt), cached=cached, generated=len(ids),
                         decode_timing=report, decode_experts=experts))
        history = prompt + ids[:-1] + [IM_END] if stopped else prompt + ids
    return dict(timed=timed, tokens=len(output), seconds=seconds, tok_s=len(output) / seconds,
                sha256=hashlib.sha256(encode(output)).hexdigest(), rows=rows)


def overhead(passes):
    """Fractional slowdown of timed passes over untimed ones."""
    if len({run["sha256"] for run in passes}) != 1:
        raise TimingCheckFailed("output changed between passes")
    spent = {timed: sum(run["seconds"] for run in passes if run["timed"] == timed) for timed in (True, False)}
    return spent[True] / spent[False] - 1


def shares(totals):
    whole = sum(totals.values()) or 1
    return {name: round(value / whole, 4) for name, value in sorted(totals.items(), key=lambda item: -item[1])}


def summarize(passes):
    reports = [row["decode_timing"] for run in passes if run["timed"] for row in run["rows"]]

    def total(field, names, cards=(0, 1)):
        return {name: sum(r["cards"][c][field][name] for r in reports for c in cards) for name in names}

    tokens = sum(r["tokens"] for r in reports)
    return dict(overhead=overhead(passes), tokens=tokens,
                ms_per_token=sum(r["total_ns"] for r in reports) / tokens / 1e6,
                groups=shares(total("groups_ns", GROUPS)),
                per_gpu=[shares(total("groups_ns", GROUPS, (c,))) for c in (0, 1)],
                gpu_work=shares(total("gpu_ns", GPU_WORK)),
                capacity=[card["expert_capacity"] for card in reports[-1]["cards"]],
                disk_read_bytes=sum(r["disk_read_bytes"] or 0 for r in reports))


def trial(binary, model, ple, token_file, length, tokens):
    raw = Path(token_file).read_bytes()
    chat = trim_to_turn(list(struct.unpack(f"<{len(raw) // 4}I", raw))[:length])
    env = dict(os.environ, ASM_MOE_V1="1", ASM_MOE_EVICT_V1="1", ASM_DECODE_TIMING_V1="1")
    with subprocess.Popen([binary, model, ple, "Q4D3", "--dual-gpu"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            if read_exact(worker, 4) != b"Q4D3" or not read_word(worker) & CAPABILITY:
                raise TimingCheckFailed("worker does not support decode timing")
            print(json.dumps(dict(warmup=run_pass(worker, chat, tokens, True))), flush=True)
            passes = []
            for timed in ORDER:
                passes.append(run_pass(worker, chat, tokens, timed))
                print(json.dumps(passes[-1]), flush=True)
        finally:
            worker.terminate()
    summary = summarize(passes)
    print(json.dumps(dict(summary=summary)), flush=True)
    if summary["overhead"] >= MAX_OVERHEAD:
        raise TimingCheckFailed(f"timing overhead {summary['overhead']:.2%} is too high")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "ple", "token_file"):
        parser.add_argument(name)
    parser.add_argument("--length", type=int, default=80000)
    parser.add_argument("--tokens", type=int, default=2000)
    trial(**vars(parser.parse_args()))
