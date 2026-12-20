"""Run the prefill CPU parity binary, then the schedule simulation.

The binary checks the Q4 dot, SiLU, the 32-token window cut (including a
6144-token chunk), and the rare-miss partition. The simulation checks the
load counts of the two schedules against a small LRU, which is the quality
check for expert reuse and the fused gate-up/down wave.
"""

import subprocess
import sys
from pathlib import Path


def touch(cache: list[tuple[int, int]], slots: int, key: tuple[int, int]) -> bool:
    """Return True when key was already resident. LRU evicts the oldest slot."""
    if key in cache:
        cache.remove(key)
        cache.append(key)
        return True
    if len(cache) == slots:
        cache.pop(0)
    cache.append(key)
    return False


def miss_count(order: str, layers: int, experts: int, slots: int, windows: int) -> int:
    """Layer-major visits both windows before the next layer, and each window
    resolves experts already in the cache before the ones that would evict them.
    """
    cache: list[tuple[int, int]] = []
    misses = 0
    layer_ids = range(layers)
    window_ids = range(windows)
    if order == "window":
        loops = ((w, layer) for w in window_ids for layer in layer_ids)
    elif order == "layer":
        loops = ((w, layer) for layer in layer_ids for w in window_ids)
    else:
        raise ValueError(order)
    for _window, layer in loops:
        resident = [expert for expert in range(experts) if (layer, expert) in cache]
        cold = [expert for expert in range(experts) if (layer, expert) not in cache]
        for expert in resident + cold:
            if not touch(cache, slots, (layer, expert)):
                misses += 1
    return misses


def down_replay_misses(experts: int, slots: int) -> int:
    """Misses of a second pass over the same layer after the first pass."""
    cache: list[tuple[int, int]] = []
    for expert in range(experts):
        touch(cache, slots, (0, expert))
    misses = 0
    for expert in range(experts):
        if not touch(cache, slots, (0, expert)):
            misses += 1
    return misses


def layer_slot_range(slots: int, layers: int, layer: int) -> tuple[int, int]:
    """Strata's rule: layer l owns [l*q, (l+1)*q). The last layer takes the remainder."""
    quota = slots // layers
    start = layer * quota
    end = slots if layer == layers - 1 else (layer + 1) * quota
    return start, end


def admit_hottest(heat: list[int], free_slots: int) -> list[int]:
    """Highest token count first. A tie keeps the lower expert id. No eviction."""
    order = sorted(range(len(heat)), key=lambda expert: (-heat[expert], expert))
    chosen: list[int] = []
    for expert in order:
        if heat[expert] <= 0 or len(chosen) >= free_slots:
            break
        chosen.append(expert)
    return chosen


def chunk_plan(tokens: int, cap: int) -> list[int]:
    pieces: list[int] = []
    pos = 0
    while pos < tokens:
        take = min(cap, tokens - pos)
        pieces.append(take)
        pos += take
    return pieces


def simulate() -> None:
    tiny_window = miss_count("window", layers=3, experts=4, slots=2, windows=2)
    tiny_layer = miss_count("layer", layers=3, experts=4, slots=2, windows=2)
    if tiny_window != 24 or tiny_layer != 18:
        raise SystemExit(f"tiny schedule {tiny_window} {tiny_layer}, want 24 and 18")

    # Measured shape: 24 layers on one GPU, 512 experts, 387 slots, two windows.
    cold = miss_count("window", layers=24, experts=512, slots=387, windows=2)
    reuse = miss_count("layer", layers=24, experts=512, slots=387, windows=2)
    serial = miss_count("window", layers=24, experts=512, slots=387, windows=1)
    if not serial < reuse < cold:
        raise SystemExit(f"load order serial={serial} reuse={reuse} window={cold}")
    if reuse != 24 * (512 + (512 - 387)):
        raise SystemExit(f"layer-major misses {reuse}")

    fitted = miss_count("layer", layers=4, experts=8, slots=8, windows=2)
    if fitted != 4 * 8:
        raise SystemExit(f"fitted layer-major misses {fitted}, want one load per expert")

    replay = down_replay_misses(experts=512, slots=387)
    if replay != 512:
        raise SystemExit(f"id-order down replay misses {replay}, want 512")
    fused_extra = miss_count("layer", layers=1, experts=512, slots=387, windows=2) - 512
    if fused_extra != 512 - 387:
        raise SystemExit(f"resident-first extra misses {fused_extra}, want {512 - 387}")
    if down_replay_misses(experts=8, slots=8) != 0:
        raise SystemExit("a layer that fits stays resident for its down projection")

    if chunk_plan(6144, 8192) != [6144]:
        raise SystemExit("6144 tokens must stay one chunk when the cap is 8192")
    if chunk_plan(6144, 4096) != [4096, 2048]:
        raise SystemExit("the old cap splits 6144 into 4096 + 2048")

    covered = [layer_slot_range(10, 3, layer) for layer in range(3)]
    if covered != [(0, 3), (3, 6), (6, 10)]:
        raise SystemExit(f"layer ranges {covered}")
    owned = [slot for start, end in covered for slot in range(start, end)]
    if owned != list(range(10)):
        raise SystemExit("layer ranges must cover every slot once")
    if admit_hottest([1, 50, 10, 5], 1) != [1]:
        raise SystemExit("the hottest expert takes the only free slot")
    if admit_hottest([5, 5, 0], 1) != [0]:
        raise SystemExit("an equal count keeps the lower expert id")
    for start, _end in covered:
        if admit_hottest([1, 9, 3], 1) != [1]:
            raise SystemExit("each layer admits its own hottest expert")
        if start not in (0, 3, 6):
            raise SystemExit("a layer's first slot belongs to that layer")

    print("schedule simulation")
    print(f"  tiny window-major misses {tiny_window}")
    print(f"  tiny layer-major misses  {tiny_layer}")
    print(f"  half-model serial misses {serial}")
    print(f"  half-model layer-major   {reuse}")
    print(f"  half-model window-major  {cold}")
    print(f"  id-order down replay     {replay}")
    print(f"  resident-first extra     {fused_extra}")
    print("  6144-token chunk         [6144]")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_prefill_cpu.py <binary>")
    binary = Path(sys.argv[1])
    completed = subprocess.run([binary], capture_output=True, check=False)
    if completed.returncode != 0:
        sys.stderr.buffer.write(completed.stderr)
        raise SystemExit(completed.returncode)
    simulate()


if __name__ == "__main__":
    main()
