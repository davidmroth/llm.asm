"""Decoding and scoring for prefill timing trials."""
import struct
from collections import defaultdict

from gpu_math_scores import ScoreError, mean, rank_kernels

GROUPS = ("gpu_math", "move_experts", "disk", "input", "bookkeeping", "other")
GPU_WORK = ("projections", "experts", "mixing", "routing", "linear_attention", "full_attention",
            "shared_expert")
EXPERT_FIELDS = ("expert_bytes", "expert_picks", "cached_picks")
HEADER = struct.Struct("<7Q")
TIMED_CARD = struct.Struct(f"<{len(GROUPS) + len(GPU_WORK) + len(EXPERT_FIELDS)}Q")
PAYLOAD_BYTES = HEADER.size + 2 * TIMED_CARD.size
MAX_OVERHEAD = 0.02
MAX_OTHER = 0.05
# A speedup must save at least this share of GPU time to be kept.
MIN_SAVING = 0.005


def decode_card(payload, index):
    values = TIMED_CARD.unpack_from(payload, HEADER.size + index * TIMED_CARD.size)
    return dict(groups_ns=dict(zip(GROUPS, values)),
                gpu_ns=dict(zip(GPU_WORK, values[len(GROUPS):])),
                **dict(zip(EXPERT_FIELDS, values[-len(EXPERT_FIELDS):])))


def decode_prefill(payload):
    """Decode PRE1 into the shape stored in request history."""
    tokens, total, disk, measured, layers, sampled, every = HEADER.unpack_from(payload)
    cards = [decode_card(payload, index) for index in range(2)]
    if sum(sum(card["groups_ns"].values()) for card in cards) != total:
        raise ScoreError("prefill timing groups do not add up to the total")
    return dict(tokens=tokens, total_ns=total, disk_read_bytes=disk if measured else None,
                layers=layers, sampled_layers=sampled, sample_every=every, cards=cards)


def total(reports, field, names, cards=(0, 1)):
    return {name: sum(r["cards"][c][field][name] for r in reports for c in cards) for name in names}


def shares(totals):
    whole = sum(totals.values()) or 1
    return {name: round(value / whole, 4) for name, value in sorted(totals.items(), key=lambda item: -item[1])}


def scaled_gpu_ms(report):
    """GPU work scaled from the sampled layers to the whole request."""
    if not report["sampled_layers"]:
        raise ScoreError("request has no GPU timing samples")
    scale = report["layers"] / report["sampled_layers"] / 1e6
    return {name: ns * scale for name, ns in total([report], "gpu_ns", GPU_WORK).items()}


def summarize(reports):
    tokens = sum(r["tokens"] for r in reports)
    seconds = sum(r["total_ns"] for r in reports) / 1e9
    experts = {f: sum(card[f] for r in reports for card in r["cards"]) for f in EXPERT_FIELDS}
    groups = total(reports, "groups_ns", GROUPS)
    return dict(tokens=tokens, seconds=seconds, tok_s=tokens / seconds,
                groups=shares(groups),
                per_gpu=[shares(total(reports, "groups_ns", GROUPS, (c,))) for c in (0, 1)],
                gpu_split=[sum(total(reports, "groups_ns", GROUPS, (c,)).values()) / 1e9 for c in (0, 1)],
                gpu_work=shares(total(reports, "gpu_ns", GPU_WORK)),
                gpu_work_per_gpu=[shares(total(reports, "gpu_ns", GPU_WORK, (c,))) for c in (0, 1)],
                explained=groups["other"] / sum(groups.values()) < MAX_OTHER,
                expert_gb=experts["expert_bytes"] / 1e9,
                hit_rate=experts["cached_picks"] / max(experts["expert_picks"], 1),
                disk_gb=sum(r["disk_read_bytes"] or 0 for r in reports) / 1e9)


def require_same_output(runs):
    if len({run["digest"] for run in runs}) != 1:
        raise ScoreError("output differs between runs")


def judge_overhead(runs):
    """Fractional slowdown of timed runs over untimed ones."""
    require_same_output(runs)
    timed = [run for run in runs if run["timed"]]
    cost = mean(timed, "seconds") / mean([run for run in runs if not run["timed"]], "seconds") - 1
    return dict(overhead=cost, acceptable=cost < MAX_OVERHEAD, summary=summarize([r["report"] for r in timed]))


def judge_speedup(base, candidate):
    """Keep a candidate whose output matches and whose GPU time drops beyond noise."""
    exact = all(run["digest"] == base[0]["digest"] for run in base + candidate)
    before = mean(base, "gpu_ms")
    saving = (before - mean(candidate, "gpu_ms")) / before
    noise = abs(base[0]["gpu_ms"] - base[-1]["gpu_ms"]) / before
    return dict(exact=exact, gpu_saving=saving, noise=noise,
                wall_saving=1 - mean(candidate, "seconds") / mean(base, "seconds"),
                keep=exact and saving > max(MIN_SAVING, noise))


def compare_sides(runs):
    require_same_output(runs)
    sides = defaultdict(list)
    for run in runs:
        sides[run["side"]].append(run)
    return {side: dict(tok_s=sum(r["tokens"] for r in mine) / sum(r["seconds"] for r in mine),
                       gpu_ms=mean(mine, "gpu_ms"), seconds=mean(mine, "seconds"))
            for side, mine in sides.items()}


def rank_prefill_kernels(rows):
    """One row per kernel in total milliseconds, with its share of GPU time."""
    ranked = rank_kernels([dict(row, us_per_token=row["ms"] * 1000, launches_per_token=row["launches"])
                           for row in rows])
    whole = sum(row["total_ms"] for row in ranked) or 1
    return [dict(row, share=round(row["total_ms"] / whole, 4)) for row in ranked]
