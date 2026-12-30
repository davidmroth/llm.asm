"""Scoring for GPU math speedup trials."""

from collections import defaultdict

# Which speedup targets each reference kernel.
FEATURE_OF = {
    "gemv_q4_0_dp4a": "project", "gemv_f32": "project",
    "rmsnorm_zero_centered": "mixer", "hc_down_silu_dp4a": "mixer", "hc_up_mix_dp4a": "mixer",
    "hc_inject_streams": "mixer", "quantize_q8_0": "mixer",
    "conv1d_silu_step": "linear", "deltanet_step": "linear", "rmsnorm_gated_sigmoid": "linear",
    "moe_router_topk": "router", "swiglu_vec": "shared", "add_gated_vec": "shared",
    "qsa_indexer_prep": "attention", "qsa_score_groups": "attention",
    "gqa_q4_sparse_splitk": "attention", "gqa_q4_splitk_reduce": "attention",
    "argmax_f32": "argmax",
}
# A speedup must save at least this much GPU time per token to be kept.
MIN_SAVING_MS = 0.05


class ScoreError(ValueError):
    """Measurements are missing or inconsistent."""


def rank_kernels(rows):
    """Combine grid shapes into one row per kernel, slowest first."""
    if not rows:
        raise ScoreError("the kernel profile is empty")
    table = defaultdict(lambda: {"gpu0_ms": 0.0, "gpu1_ms": 0.0, "launches": 0.0})
    for row in rows:
        entry = table[row["kernel"]]
        entry[f"gpu{row['gpu']}_ms"] += row["us_per_token"] / 1000
        entry["launches"] += row["launches_per_token"]
    ranked = [dict(kernel=name, total_ms=e["gpu0_ms"] + e["gpu1_ms"], **e) for name, e in table.items()]
    return sorted(ranked, key=lambda r: -r["total_ms"])


def rank_features(ranked, available):
    """Order the available speedups by the time their target kernels take."""
    cost = {name: 0.0 for name in available}
    for row in ranked:
        feature = FEATURE_OF.get(row["kernel"])
        if feature in cost:
            cost[feature] += row["total_ms"]
    return sorted(cost, key=lambda name: -cost[name])


def summarize_report(report):
    """Per-token milliseconds from one decode timing report."""
    tokens, sampled = report["tokens"], report["sampled_tokens"]
    if not tokens or not sampled:
        raise ScoreError("reply has no GPU timing samples")
    cards = report["cards"]
    spans = [{name: ns / sampled / 1e6 for name, ns in card["gpu_ns"].items()} for card in cards]
    compute = sum(card["groups_ns"][g] for card in cards for g in ("launch", "gpu_wait", "select"))
    return dict(ms=report["total_ns"] / tokens / 1e6,
                gpu_ms=sum(sum(card.values()) for card in spans),
                compute_ms=compute / tokens / 1e6,
                spans=spans, capacity=[card["expert_capacity"] for card in cards])


def mean(runs, field):
    return sum(run[field] for run in runs) / len(runs)


# The output head runs outside the timed GPU spans.
OUTSIDE_SPANS = ("argmax",)


def judge(base, candidate, feature=""):
    """Decide whether a candidate is an exact, measurable win over the base."""
    exact = all(run["digest"] == base[0]["digest"] for run in base + candidate)
    field = "compute_ms" if feature in OUTSIDE_SPANS else "gpu_ms"
    saving = mean(base, field) - mean(candidate, field)
    spread = abs(base[0][field] - base[-1][field])
    return dict(exact=exact, gpu_saving_ms=mean(base, "gpu_ms") - mean(candidate, "gpu_ms"), noise_ms=spread,
                compute_saving_ms=mean(base, "compute_ms") - mean(candidate, "compute_ms"),
                keep=exact and saving > max(MIN_SAVING_MS, spread))


def setting(features):
    return ",".join(["none", *features])


def compare_pairs(runs):
    """Speed of each side over reversed pairs. Raises when output differs."""
    if len({run["digest"] for run in runs}) != 1:
        raise ScoreError("output differs between runs")
    sides = {}
    for side in dict.fromkeys(run["side"] for run in runs):
        mine = [run for run in runs if run["side"] == side]
        sides[side] = dict(tok_s=sum(r["tokens"] for r in mine) / sum(r["seconds"] for r in mine),
                           gpu_ms=mean(mine, "gpu_ms"), compute_ms=mean(mine, "compute_ms"),
                           prefill_s=mean(mine, "prefill_s"), capacity=mine[-1]["capacity"])
    return sides


def compare_builds(runs):
    """compare_pairs plus the extra output checks and cold prefill time."""
    if len({tuple(run["checks"]) for run in runs}) != 1:
        raise ScoreError("output checks differ between builds")
    sides = compare_pairs(runs)
    if len({tuple(side["capacity"]) for side in sides.values()}) != 1:
        raise ScoreError("expert capacity differs between builds")
    for side, summary in sides.items():
        summary["cold_prefill_s"] = mean([run for run in runs if run["side"] == side], "cold_prefill_s")
    return sides
