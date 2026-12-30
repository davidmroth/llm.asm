"""Compare per-layer serial and batched residual dumps.

Each residual file uses the prefill dump header:

    magic, layer, n_tokens, row_floats, split_layer, step, reserved, reserved

Router sidecars use magic 0x3152444C and store uint32 expert IDs.
The first layer whose watched step differs is the one to inspect.
"""

from __future__ import annotations

import array
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

RESIDUAL_MAGIC = 0x31524650
ROUTER_MAGIC = 0x3152444C
HEADER = struct.Struct("<8I")
WATCHED_STEPS = (0, 13)
LINEAR_STAGES = {
    "Q": "QKV projection", "Z": "gate projection",
    "U": "DeltaNet control A", "V": "DeltaNet control B",
    "C": "causal convolution", "D": "DeltaNet output",
}
STAGES = {
    "I": "attention input", "N": "attention norm/mix", **LINEAR_STAGES,
    "Y": "attention projection", "A": "after attention", "M": "expert norm/mix",
    "R": "router", "E": "after the layer",
}


def load_residual(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < HEADER.size:
        raise SystemExit(f"{path}: header is short")
    magic, layer, n_tokens, row_floats, split_layer, step, _, _ = HEADER.unpack_from(data)
    if magic != RESIDUAL_MAGIC:
        raise SystemExit(f"{path}: bad residual magic {magic:#x}")
    payload = n_tokens * row_floats * 4
    if len(data) != HEADER.size + payload:
        raise SystemExit(f"{path}: {len(data)} bytes, expected {HEADER.size + payload}")
    values = array.array("f")
    values.frombytes(data[HEADER.size :])
    if sys.byteorder != "little":
        values.byteswap()
    return {
        "layer": layer,
        "n": n_tokens,
        "row": row_floats,
        "split": split_layer,
        "step": step,
        "values": values,
    }


def load_router(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < HEADER.size:
        raise SystemExit(f"{path}: header is short")
    magic, layer, count, topk, step, _, _, _ = HEADER.unpack_from(data)
    if magic != ROUTER_MAGIC:
        raise SystemExit(f"{path}: bad router magic {magic:#x}")
    payload = count * 4
    if len(data) != HEADER.size + payload:
        raise SystemExit(f"{path}: {len(data)} bytes, expected {HEADER.size + payload}")
    ids = array.array("I")
    ids.frombytes(data[HEADER.size :])
    if sys.byteorder != "little":
        ids.byteswap()
    return {"layer": layer, "count": count, "topk": topk, "step": step, "ids": ids}


def residual_delta(serial: dict, batched: dict) -> tuple[float, int | None]:
    if serial["row"] != batched["row"] or serial["n"] != batched["n"]:
        raise SystemExit("serial and batched residual shapes differ")
    worst = 0.0
    first = None
    for lane, (left, right) in enumerate(zip(serial["values"], batched["values"])):
        if not math.isfinite(left) or not math.isfinite(right):
            raise SystemExit(f"non-finite residual at lane {lane}")
        delta = abs(left - right)
        if delta > worst:
            worst = delta
        if first is None and delta != 0.0:
            first = lane
    return worst, first


def residual_name(kind: str, step: int, layer: int, stage: str) -> str:
    return f"ld-{kind}-{step:02d}-L{layer:02d}-{stage}.bin"


def router_name(kind: str, step: int, layer: int) -> str:
    return f"ld-{kind}-{step:02d}-L{layer:02d}-R.ids"


def load_stage(directory: Path, kind: str, step: int, layer: int, stage: str) -> dict:
    router = stage == "R"
    name = router_name(kind, step, layer) if router else residual_name(kind, step, layer, stage)
    path = directory / name
    if not path.is_file():
        raise SystemExit(f"incomplete trace: missing {name}")
    row = load_router(path) if router else load_residual(path)
    if (row["layer"], row["step"]) != (layer, step):
        raise SystemExit(f"{name}: unexpected layer or step")
    if router and (not row["count"] or row["count"] != row["topk"]):
        raise SystemExit(f"{name}: incomplete router row")
    if not router and (row["n"] != 1 or not row["row"]):
        raise SystemExit(f"{name}: expected one nonempty residual row")
    return row


def stage_difference(left: dict, right: dict, stage: str) -> str | None:
    if stage == "R":
        if left["topk"] != right["topk"]:
            raise SystemExit("router sizes differ")
        if left["ids"] != right["ids"]:
            return f"ids differ serial={list(left['ids'])} batched={list(right['ids'])}"
        return None
    if left["split"] != right["split"]:
        raise SystemExit("device splits differ")
    worst, lane = residual_delta(left, right)
    return None if lane is None else f"differ max_abs={worst:.8g} first_lane={lane}"


def compare_directory(directory: Path, layers: int) -> tuple[str, bool]:
    if layers <= 0:
        raise SystemExit("expected a positive layer count")
    lines: list[str] = []
    first_failure = None
    for layer in range(layers):
        linear = any(
            (directory / residual_name(kind, step, layer, stage)).exists()
            for kind in ("s", "b") for step in WATCHED_STEPS for stage in LINEAR_STAGES
        )
        for step in WATCHED_STEPS:
            for stage, label in STAGES.items():
                if stage in LINEAR_STAGES and not linear:
                    continue
                left = load_stage(directory, "s", step, layer, stage)
                right = load_stage(directory, "b", step, layer, stage)
                difference = stage_difference(left, right, stage)
                location = f"step {step} layer {layer} {label}"
                lines.append(f"{location}: {difference or 'match'}")
                if difference and first_failure is None:
                    first_failure = location
    if first_failure is None:
        lines.append("first difference: none")
        return "\n".join(lines) + "\n", True
    lines.append(f"first difference: {first_failure}")
    return "\n".join(lines) + "\n", False


def write_residual(path: Path, layer: int, step: int, values: list[float]) -> None:
    payload = array.array("f", values)
    header = HEADER.pack(RESIDUAL_MAGIC, layer, 1, len(values), 24, step, 0, 0)
    path.write_bytes(header + payload.tobytes())


def write_router(path: Path, layer: int, step: int, ids: list[int]) -> None:
    payload = array.array("I", ids)
    header = HEADER.pack(ROUTER_MAGIC, layer, len(ids), len(ids), step, 0, 0, 0)
    path.write_bytes(header + payload.tobytes())


def check_writer(binary: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run([binary.resolve()], cwd=root, check=True)
        if len(list(root.iterdir())) != 8:
            raise SystemExit("writer captured unexpected rows")
        for kind in ("s", "b"):
            for step, values, ids in ((0, [1, 2, 3], [7, 9]), (13, [4, 5, 6], [10, 12])):
                if list(load_stage(root, kind, step, 47, "A")["values"]) != values:
                    raise SystemExit("writer selected the wrong residual row")
                if list(load_stage(root, kind, step, 47, "R")["ids"]) != ids:
                    raise SystemExit("writer selected the wrong router row")


def self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for step in WATCHED_STEPS:
            for layer in range(2):
                for kind in ("s", "b"):
                    for stage in STAGES.keys() - {"R"}:
                        write_residual(root / residual_name(kind, step, layer, stage), layer, step, [1.0, 2.0])
                    write_router(root / router_name(kind, step, layer), layer, step, [7, 9])
        text, ok = compare_directory(root, 2)
        if not ok:
            raise SystemExit(text)
        write_residual(root / residual_name("b", 13, 1, "A"), 1, 13, [1.0, 9.0])
        text, ok = compare_directory(root, 2)
        if ok or "first difference: step 13 layer 1 after attention" not in text:
            raise SystemExit(text)
        write_router(root / router_name("b", 0, 0), 0, 0, [7, 8])
        text, ok = compare_directory(root, 2)
        if ok or "first difference: step 0 layer 0 router" not in text:
            raise SystemExit(text)
        write_residual(root / residual_name("b", 0, 0, "N"), 0, 0, [1.0, 8.0])
        text, ok = compare_directory(root, 2)
        if ok or "first difference: step 0 layer 0 attention norm/mix" not in text:
            raise SystemExit(text)
    print("compare_layer_residual self-test passed")


def main() -> None:
    if len(sys.argv) in (2, 3) and sys.argv[1] == "--self-test":
        if len(sys.argv) == 3:
            check_writer(Path(sys.argv[2]))
        self_test()
        return
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <dump-dir> <layers> | --self-test")
    text, ok = compare_directory(Path(sys.argv[1]), int(sys.argv[2]))
    sys.stdout.write(text)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
