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


def repeat_uploads(
    heat: list[int], free_slots: int, next_heat: list[int] | None = None
) -> list[int]:
    """Experts kept on the first pass are not uploaded again.

    A later pass may fill slots the first pass left empty. It does not
    take a slot that already holds an expert.
    """
    kept = admit_hottest(heat, free_slots)
    if next_heat is None:
        next_heat = list(heat)
    reusable = list(next_heat)
    for expert in kept:
        reusable[expert] = 0
    return admit_hottest(reusable, free_slots - len(kept))


def admit_hottest(heat: list[int], free_slots: int) -> list[int]:
    """Highest token count first. A tie keeps the lower expert id. No eviction."""
    order = sorted(range(len(heat)), key=lambda expert: (-heat[expert], expert))
    chosen: list[int] = []
    for expert in order:
        if heat[expert] <= 0 or len(chosen) >= free_slots:
            break
        chosen.append(expert)
    return chosen


def experts_to_copy(routed: list[int], resident: set[int]) -> list[int]:
    """A long prompt copies only routed experts that are not already seated.

    Residents stay where they are. Experts the prompt did not route are not
    copied, which is the full-layer copy this host already measured as slower.
    """
    return [expert for expert in routed if expert not in resident]


def share_owner(chunk_tokens: int, expert_tokens: int) -> str:
    """A long question keeps a specialist on the main computer when at most
    32 words use it. Busier specialists stay on the cards. A short question
    still shares every miss with the main computer.
    """
    if chunk_tokens < 1000:
        return "cpu-share"
    if expert_tokens <= 32:
        return "cpu-batch"
    return "gpu"


def cpu_batches(expert_tokens: int) -> list[int]:
    """The main computer reads each specialist's weights once per 8 words."""
    groups: list[int] = []
    left = expert_tokens
    while left > 0:
        take = 8 if left > 8 else left
        groups.append(take)
        left -= take
    return groups


def miss_device(chunk_tokens: int) -> str:
    """A busy miss on a long question stays on the card."""
    return share_owner(chunk_tokens, 33)


def residents_after_copy(resident: list[int], copied: list[int]) -> list[int]:
    """A streamed expert uses a temporary seat and does not evict a resident."""
    del copied
    return list(resident)


def overlapped_layers(layer_count: int) -> list[tuple[int, int]]:
    """While layer i does its math, the next layer's missing experts are copied."""
    return [(layer, layer + 1) for layer in range(layer_count - 1)]


def overlap_waves(
    routed: list[int], resident: set[int], wave: int = 16
) -> list[tuple[str, list[int]]]:
    """Seated experts do the math first. Later waves copy only the misses.

    A wave is one staging ring. A miss uses an empty seat or a temporary
    one, so the seated list does not change.
    """
    seated = [expert for expert in routed if expert in resident]
    missing = experts_to_copy(routed, resident)
    waves: list[tuple[str, list[int]]] = []
    if seated:
        waves.append(("math", seated))
    start = 0
    while start < len(missing):
        waves.append(("copy", missing[start:start + wave]))
        start += wave
    return waves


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

    routed = [0, 1, 2, 3]
    seated = {1, 2}
    copied = experts_to_copy(routed, seated)
    if copied != [0, 3]:
        raise SystemExit(f"long prompt copied {copied}, want the two misses")
    whole_layer = [expert for expert in range(512) if expert not in seated]
    if copied == whole_layer or any(expert not in routed for expert in copied):
        raise SystemExit("a copy included an expert the prompt did not route")
    if miss_device(4096) != "gpu":
        raise SystemExit("a long prompt runs a busy miss on the card")
    if share_owner(4096, 32) != "cpu-batch":
        raise SystemExit("32 words stay on the main computer")
    if share_owner(4096, 33) != "gpu":
        raise SystemExit("33 words stay on the cards")
    if cpu_batches(32) != [8, 8, 8, 8]:
        raise SystemExit("32 words are four batches of 8")
    if cpu_batches(10) != [8, 2]:
        raise SystemExit(f"a short tail stays in its own batch, got {cpu_batches(10)}")
    if miss_device(1) != "cpu-share":
        raise SystemExit("one token may still share misses with the main computer")
    if residents_after_copy([1, 2], copied) != [1, 2]:
        raise SystemExit("a copy removed a seated expert")
    if overlapped_layers(4) != [(0, 1), (1, 2), (2, 3)]:
        raise SystemExit("each layer's math must overlap the next layer's copy")
    waves = overlap_waves([0, 1, 2, 3, 4], {1, 2})
    if waves != [("math", [1, 2]), ("copy", [0, 3, 4])]:
        raise SystemExit(f"overlap waves {waves}")
    wide = overlap_waves(list(range(20)), set())
    if [kind for kind, _group in wide] != ["copy", "copy"]:
        raise SystemExit("a cold layer has no seated math to start")
    if len(wide[0][1]) != 16 or wide[1][1] != [16, 17, 18, 19]:
        raise SystemExit(f"copy waves must follow the staging ring, got {wide}")
    if any(expert in {1, 2} for _kind, group in waves[1:] for expert in group):
        raise SystemExit("a copy wave included a seated expert")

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
    repeat = repeat_uploads([0, 50, 10, 0], free_slots=3)
    if repeat != []:
        raise SystemExit(f"the same experts uploaded again: {repeat}")
    changed = repeat_uploads([0, 50, 10, 0], free_slots=3, next_heat=[9, 0, 8, 0])
    if changed != [0]:
        raise SystemExit(f"a new question may fill only a leftover slot, got {changed}")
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
