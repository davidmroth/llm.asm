"""Grouped matrix-vector projections."""

from ptx import (ZERO, Kernel, accumulate_q4, butterfly, lane_id, load_q4, load_q8, pointers, silu,
                 store_row, words)

SEGMENTS = 6
WARPS = 4
F32_BATCH = 10
Q4_BATCH = 5
STAGE_STEPS = 20


def f32_row(k, w, x, columns):
    """gemv_f32 for one row with loads issued in batches. w and x point at the lane."""
    acc = k.f("mov.f32", ZERO)
    steps = columns // 128
    for first in range(0, steps, F32_BATCH):
        batch = range(first, min(first + F32_BATCH, steps))
        loaded = [(k.load_vec(w, 4, i * 512, "global.nc"), k.load_vec(x, 4, i * 512, "global.nc"))
                  for i in batch]
        for weights, values in loaded:
            for weight, value in zip(weights, values):
                k.into(acc, "fma.rn.f32", weight, value, acc)
    return butterfly(k, acc)


def staged_f32_row(k, w, x, columns, lane, warp):
    """f32_row for long rows: every warp fetches, then warp 0 accumulates in order."""
    steps = columns // 128
    stage = k.alloc("stage", 2 * STAGE_STEPS * 512)
    mine, fetch = k.sat(stage, lane, 16), k.sat(stage, k.u("mad.lo.u32", warp, 32, lane), 16)
    w, x = k.at(w, warp, 512), k.at(x, warp, 512)
    acc = k.f("mov.f32", ZERO)
    for first in range(0, steps, STAGE_STEPS):
        for i in range(0, STAGE_STEPS, WARPS):
            for half, source in enumerate((w, x)):
                k.emit(f"cp.async.ca.shared.global [{fetch}+{(half * STAGE_STEPS + i) * 512}], "
                       f"[{source}+{(first + i) * 512}], 16")
        k.emit("cp.async.wait_all")
        k.barrier()
        done = k.label("ACCUMULATED")
        k.jump(done, k.pred("ne.u32", warp, 0))
        for i in range(STAGE_STEPS):
            weights = k.load_vec(mine, 4, i * 512, "shared")
            values = k.load_vec(mine, 4, (STAGE_STEPS + i) * 512, "shared")
            for weight, value in zip(weights, values):
                k.into(acc, "fma.rn.f32", weight, value, acc)
        k.place(done)
        k.barrier()
    return butterfly(k, acc)


def q4_row(k, wq, ws, xq, xmeta, blocks, lane):
    """gemv_q4_0_dp4a for one row. Pointers address the lane's first block."""
    acc = k.f("mov.f32", ZERO)
    steps = (blocks + 31) // 32
    for first in range(0, steps, Q4_BATCH):
        loaded = []
        for i in range(first, min(first + Q4_BATCH, steps)):
            tail = k.pred("lt.u32", lane, blocks - i * 32) if (i + 1) * 32 > blocks else None
            loaded.append((tail, load_q4(k, wq, ws, i * 32, tail), load_q8(k, xq, xmeta, i * 32, when=tail)))
        for tail, weight, activation in loaded:
            skip = k.label("TAIL")
            if tail:
                k.jump(skip, "!" + tail)
            accumulate_q4(k, acc, weight, activation)
            if tail:
                k.place(skip)
    return butterfly(k, acc)


def segment_params():
    return [param for i in range(SEGMENTS)
            for param in pointers(f"w{i}", f"s{i}", f"y{i}") + words(f"end{i}")]


def select_segment(k, cta):
    """Pick the segment owning this CTA. Returns (w, s, y, local CTA)."""
    w, s, y = (k.d("mov.u64", k.arg[f"{n}0"]) for n in "wsy")
    local = k.u("mov.u32", cta)
    for i in range(1, SEGMENTS):
        start = k.arg[f"end{i - 1}"]
        later = k.pred("ge.u32", cta, start)
        for target, name in ((w, "w"), (s, "s"), (y, "y")):
            k.into(target, "mov.u64", k.arg[f"{name}{i}"], when=later)
        k.into(local, "sub.u32", cta, start, when=later)
    return w, s, y, local


def project(columns, scaled_silu=False):
    name = f"fast_{'down' if scaled_silu else 'project'}_{columns}"
    blocks = columns // 32
    params = pointers("xq", "xmeta", "x") + ([("f32", "scale")] if scaled_silu else []) + segment_params()
    k = Kernel(name, f"Up to {SEGMENTS} projections of one {columns}-wide input.\n"
               f"Q4 segments use {WARPS} rows per CTA; segments with s=0 are FP32 with one row per CTA.\n"
               f"end_i is the cumulative CTA count. blockDim=(32,{WARPS}).", params)
    lane, warp = lane_id(k), k.u("mov.u32", "%tid.y")
    w, s, y, local = select_segment(k, k.u("mov.u32", "%ctaid.x"))
    as_f32 = k.label("F32")
    k.jump(as_f32, k.pred("eq.u64", s, 0))
    row = k.u("mad.lo.u32", local, WARPS, warp)
    first = k.u("mad.lo.u32", row, blocks, lane)
    acc = q4_row(k, k.at(w, first, 16), k.at(s, first, 2), k.at(k.arg["xq"], lane, 32),
                 k.at(k.arg["xmeta"], lane, 8), blocks, lane)
    if scaled_silu:
        acc = silu(k, k.f("mul.rn.f32", acc, k.arg["scale"]))
    store_row(k, y, row, acc, lane)
    k.leave()
    k.place(as_f32)
    column = k.u("mad.lo.u32", local, columns, k.u("shl.b32", lane, 2))
    row_w, row_x = k.at(w, column, 4), k.at(k.arg["x"], lane, 16)
    if columns > 4096:
        acc = staged_f32_row(k, row_w, row_x, columns, lane, warp)
        k.leave(k.pred("ne.u32", warp, 0))
    else:
        k.leave(k.pred("ne.u32", warp, 0))
        acc = f32_row(k, row_w, row_x, columns)
    store_row(k, y, local, acc, lane)
    k.leave()
    return k


def kernels():
    return [project(2560), project(6144), project(640), project(10240, scaled_silu=True)]
