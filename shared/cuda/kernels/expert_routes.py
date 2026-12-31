"""Expert assignments and their grouped layout, as moe_bucket_tokens writes it."""

from dataclasses import dataclass

import numpy as np

from exact_compare import ExactMismatch

TILE = 32
LOADS = ("even", "uneven", "crowded")


def choose_experts(rng, tokens, topk, experts, load="even"):
    """Distinct experts per token. `uneven` favors a few experts; `crowded`
    sends every token to the same ones and leaves the rest idle."""
    if load not in LOADS:
        raise ValueError(f"unknown expert load {load}")
    scores = rng.random((tokens, experts))
    if load == "uneven":
        popularity = 1.0 / np.arange(1, experts + 1)
        scores = np.log(scores + 1e-12) / rng.permutation(popularity)
    if load == "crowded":
        scores = np.broadcast_to(np.arange(experts, dtype=float), (tokens, experts))
    return np.argsort(-scores, axis=1)[:, :topk].astype(np.uint32).ravel()


@dataclass(frozen=True)
class GroupedRoutes:
    tasks: np.ndarray
    tile_count: int
    tokens: np.ndarray
    origin: np.ndarray
    weights: np.ndarray


def task_table(ids, experts):
    """The (expert, start, end, 0) rows behind a 16-byte count header."""
    counts = np.bincount(ids, minlength=experts)
    ends = np.cumsum(counts)
    rows = [(expert, start, int(ends[expert]), 0)
            for expert in range(experts)
            for start in range(int(ends[expert] - counts[expert]), int(ends[expert]), TILE)]
    return np.array([(len(rows), 0, 0, 0), *rows], np.uint32), len(rows)


def group_routes(ids, weights, topk, experts):
    origin = np.argsort(ids, kind="stable").astype(np.uint32)
    tasks, tiles = task_table(ids, experts)
    return GroupedRoutes(tasks, tiles, origin // topk, origin, weights[origin])


def canonical_grouping(outputs, topk):
    """Reorder each expert's slots by origin.

    The reference kernel fills slots with atomics, so their order inside one
    expert varies between runs and no later result depends on it.
    """
    tasks = np.frombuffer(outputs["tasks"], np.uint32).reshape(-1, 4)
    origin = np.frombuffer(outputs["origin"], np.uint32)
    tokens = np.frombuffer(outputs["tokens"], np.uint32)
    weights = np.frombuffer(outputs["weights"], np.uint32)
    if not np.array_equal(np.sort(origin), np.arange(len(origin))):
        raise ExactMismatch("grouping: slots are not a permutation of the assignments")
    if not np.array_equal(tokens, origin // topk):
        raise ExactMismatch("grouping: a slot's token does not match its assignment")
    order = np.arange(len(origin))
    tiles = tasks[1:1 + int(tasks[0, 0])]
    # Tiles of one expert share its end, so the first tile spans the expert.
    for _, start, end, _ in tiles[np.unique(tiles[:, 0], return_index=True)[1]]:
        order[start:end] = start + np.argsort(origin[start:end])
    return {**outputs, "origin": origin[order].tobytes(), "tokens": tokens[order].tobytes(),
            "weights": weights[order].tobytes()}
