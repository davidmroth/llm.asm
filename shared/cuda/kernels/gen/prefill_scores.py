"""Tiled FP32 projections that keep gemm_f32_batched's arithmetic."""

from ptx import ZERO, Kernel, lane_id, pointers, shuffle, words

STEP = 512  # Bytes one warp consumes per row and step.
PARAMS = pointers("w", "x", "y") + words("M", "B", "K") + pointers("w2", "y2")


def dot4(k, acc, weights, values):
    for weight, value in zip(weights, values):
        k.into(acc, "fma.rn.f32", weight, value, acc)


def scatter_sum(k, values, lane):
    """Butterfly-sum up to 32 values at once, leaving one sum per lane.

    Each step halves the values a lane holds. Addition commutes, so every
    sum equals the reference butterfly. Returns (sum, index of the sum).
    """
    values = list(values)
    index = k.u("mov.u32", 0)
    mask = 16
    while mask:
        if len(values) == 1:
            k.into(values[0], "add.f32", values[0], shuffle(k, values[0], mask))
        else:
            half = len(values) // 2
            upper = k.pred("ne.u32", k.u("and.b32", lane, mask), 0)
            k.into(index, "add.u32", index, half, when=upper)
            kept = []
            for low, high in zip(values[:half], values[half:]):
                send = k.f("selp.f32", low, high, upper)
                keep = k.f("selp.f32", high, low, upper)
                kept.append(k.f("add.f32", keep, shuffle(k, send, mask)))
            values = kept
        mask //= 2
    return values[0], index


def clamp(k, index, limit):
    return k.u("min.u32", index, k.u("sub.u32", limit, 1))


def row_pointer(k, base, index, stride, lane):
    return k.d("mad.wide.u32", index, stride, k.at(base, lane, 16))


def store_scattered(k, total, index, lane, row0, token0, rows, tokens):
    """Store output `index` = row * tokens + token of this warp's tile."""
    count = rows * tokens
    row = k.u("add.u32", row0, k.u("shr.u32", index, tokens.bit_length() - 1))
    token = k.u("add.u32", token0, k.u("and.b32", index, tokens - 1))
    valid = k.both(k.pred("lt.u32", row, k.arg["M"]), k.pred("lt.u32", token, k.arg["B"]))
    if count < 32:
        valid = k.both(valid, k.pred("eq.u32", k.u("and.b32", lane, 32 // count - 1), 0))
    k.store(k.at(k.arg["y"], k.u("mad.lo.u32", token, k.arg["M"], row), 4), total, when=valid)


def finish(k, accs, lane, row0, token0, rows, tokens):
    total, index = scatter_sum(k, accs, lane)
    store_scattered(k, total, index, lane, row0, token0, rows, tokens)
    k.leave()


def direct(name, rows, tokens, warps):
    """One warp computes rows x tokens straight from global memory."""
    k = Kernel(name, f"gemm_f32_batched with {rows} rows x {tokens} tokens per warp.\n"
               f"K is a multiple of 128. gridDim=(ceil(M/{rows * warps}), ceil(B/{tokens})), "
               f"blockDim=(32,{warps}).", PARAMS)
    lane = lane_id(k)
    warp = k.u("mad.lo.u32", k.u("mov.u32", "%ctaid.x"), warps, k.u("mov.u32", "%tid.y"))
    row0, token0 = k.u("mul.lo.u32", warp, rows), k.u("mul.lo.u32", k.u("mov.u32", "%ctaid.y"), tokens)
    k.leave(k.pred("ge.u32", row0, k.arg["M"]))
    stride = k.u("shl.b32", k.arg["K"], 2)
    w = [row_pointer(k, k.arg["w"], clamp(k, k.u("add.u32", row0, i), k.arg["M"]), stride, lane)
         for i in range(rows)]
    x = [row_pointer(k, k.arg["x"], clamp(k, k.u("add.u32", token0, i), k.arg["B"]), stride, lane)
         for i in range(tokens)]
    accs = [k.f("mov.f32", ZERO) for _ in range(rows * tokens)]
    left, loop = k.u("mov.u32", k.arg["K"]), k.label("STEP")
    k.place(loop)
    weights = [k.load_vec(p, 4, 0, "global.nc") for p in w]
    values = [k.load_vec(p, 4, 0, "global.nc") for p in x]
    for r in range(rows):
        for t in range(tokens):
            dot4(k, accs[r * tokens + t], weights[r], values[t])
    for p in w + x:
        k.into(p, "add.u64", p, STEP)
    k.into(left, "sub.u32", left, 128)
    k.jump(loop, k.pred("ne.u32", left, 0))
    finish(k, accs, lane, row0, token0, rows, tokens)
    return k


class Stage:
    """Double-buffered shared copies of `count` rows, one step each."""

    def __init__(self, k, base, first, count, limit, stride, lane, warp, warps):
        self.k, self.count = k, count
        self.shared = k.alloc("stage" + str(len(k.shared)), 2 * count * STEP)
        self.copies = []
        for i in range(0, count, warps):
            slot = k.u("add.u32", warp, i)
            source = row_pointer(k, base, clamp(k, k.u("add.u32", first, slot), limit), stride, lane)
            self.copies.append((k.sat(k.sat(self.shared, slot, STEP), lane, 16), source))

    def fetch(self, bank):
        for target, source in self.copies:
            self.k.emit(f"cp.async.cg.shared.global [{target}+{bank * self.count * STEP}], [{source}], 16")
            self.k.into(source, "add.u64", source, STEP)

    def read(self, reader, bank, i):
        return self.k.load_vec(reader, 4, (bank * self.count + i) * STEP, "shared")


def staged(name, rows, tokens, row_warps, token_warps):
    """Warps of one CTA share staged rows and tokens."""
    warps = row_warps * token_warps
    tile_rows, tile_tokens = rows * row_warps, tokens * token_warps
    k = Kernel(name, f"gemm_f32_batched over staged {tile_rows} x {tile_tokens} tiles.\n"
               f"K is a multiple of 256. gridDim=(ceil(M/{tile_rows}), ceil(B/{tile_tokens})), "
               f"blockDim=(32,{warps}).", PARAMS)
    lane, warp = lane_id(k), k.u("mov.u32", "%tid.y")
    tile_row = k.u("mul.lo.u32", k.u("mov.u32", "%ctaid.x"), tile_rows)
    tile_token = k.u("mul.lo.u32", k.u("mov.u32", "%ctaid.y"), tile_tokens)
    stride = k.u("shl.b32", k.arg["K"], 2)
    w = Stage(k, k.arg["w"], tile_row, tile_rows, k.arg["M"], stride, lane, warp, warps)
    x = Stage(k, k.arg["x"], tile_token, tile_tokens, k.arg["B"], stride, lane, warp, warps)
    local_row = k.u("mul.lo.u32", k.u("and.b32", warp, row_warps - 1), rows)
    local_token = k.u("mul.lo.u32", k.u("shr.u32", warp, row_warps.bit_length() - 1), tokens)
    w_read = k.sat(k.sat(w.shared, local_row, STEP), lane, 16)
    x_read = k.sat(k.sat(x.shared, local_token, STEP), lane, 16)
    accs = [k.f("mov.f32", ZERO) for _ in range(rows * tokens)]

    def fetch(bank):
        w.fetch(bank)
        x.fetch(bank)
        k.emit("cp.async.commit_group")

    def compute(bank):
        weights = [w.read(w_read, bank, i) for i in range(rows)]
        for t in range(tokens):
            values = x.read(x_read, bank, t)
            for r in range(rows):
                dot4(k, accs[r * tokens + t], weights[r], values)

    fetch(0)
    left, loop, last = k.u("mov.u32", k.arg["K"]), k.label("PAIR"), k.label("LAST")
    k.place(loop)
    fetch(1)
    k.emit("cp.async.wait_group 1")
    k.barrier()
    compute(0)
    k.barrier()
    k.into(left, "sub.u32", left, 256)
    k.jump(last, k.pred("eq.u32", left, 0))
    fetch(0)
    k.emit("cp.async.wait_group 1")
    k.barrier()
    compute(1)
    k.barrier()
    k.jump(loop)
    k.place(last)
    k.emit("cp.async.wait_group 0")
    k.barrier()
    compute(1)
    finish(k, accs, lane, k.u("add.u32", tile_row, local_row), k.u("add.u32", tile_token, local_token),
           rows, tokens)
    return k


def kernels():
    return [staged("pf_scores", 4, 8, 4, 2), direct("pf_scores_narrow", 4, 4, 1)]
