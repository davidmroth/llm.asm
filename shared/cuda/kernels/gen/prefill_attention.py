"""Sparse attention selection steps for prefill."""

from attention import IDX_DIM, IDX_HEADS, ROPE
from ptx import ONE, ZERO, Kernel, butterfly, f32_literal, lane_id, mem, pointers, shuffle, vec, words

ROW = (IDX_HEADS + 1) * IDX_DIM * 4
KEY_ROW = IDX_DIM * 2
GROUPS, WARPS = 32, 8


def fold_group(k, source, tail, first, start, end):
    """Sum the keys of the group beginning at position `first` that fall inside [start, end)."""
    total = k.f("mov.f32", ZERO)
    k.into(total, "ld.global.f32", mem(tail), when=k.pred("lt.u32", first, start))
    for i in range(4):
        position = k.u("add.u32", first, i)
        inside = k.both(k.pred("ge.u32", position, start), k.pred("lt.u32", position, end))
        value = k.op("f32", "ld.global.f32", mem(k.at(source, k.u("sub.u32", position, start), ROW)),
                     when=inside)
        k.into(total, "mov.f32" if i == 0 else "add.f32", *([value] if i == 0 else [total, value]), when=inside)
    return total


def normalize(k, value, d, lane):
    sums = k.alloc("sred", 16)
    total = butterfly(k, k.f("mul.rn.f32", value, value))
    k.store(k.sat(sums, k.u("shr.u32", d, 5), 4), total, space="shared", when=k.pred("eq.u32", lane, 0))
    k.barrier()
    parts = k.load_vec(sums, 4, space="shared")
    total = parts[0]
    for part in parts[1:]:
        total = k.f("add.f32", total, part)
    mean = k.f("div.rn.f32", total, k.f("cvt.rn.f32.u32", k.arg["hd"]))
    inverse = k.f("rsqrt.approx.f32", k.f("add.f32", mean, k.arg["eps"]))
    weight = k.load(k.at(k.arg["kln"], d, 4), 0, "global.nc")
    return k.f("mul.rn.f32", k.f("mul.rn.f32", value, inverse), k.f("add.f32", weight, ONE))


def store_half(k, address, value, offset=0, when=None):
    k.store(address, k.op("b16", "cvt.rn.f16.f32", value), offset, kind="b16", when=when)


def key_prep():
    k = Kernel("pf_qsa_keys", "qsa_indexer_prep_k_only with one CTA per four-token group.\n"
               "gridDim=(start%4 + B + 3)/4, blockDim=128.",
               pointers("qk", "kln", "tail", "kcache") + words("start", "B", "nh", "hd", "rdim") +
               [("f32", "theta"), ("f32", "eps")] + pointers("mrope"))
    d, lane, index = k.u("mov.u32", "%tid.x"), lane_id(k), k.u("mov.u32", "%ctaid.x")
    start = k.arg["start"]
    end = k.u("add.u32", start, k.arg["B"])
    group = k.u("add.u32", k.u("shr.u32", start, 2), index)
    first = k.u("shl.b32", group, 2)
    source = k.d("add.u64", k.at(k.arg["qk"], d, 4), IDX_HEADS * IDX_DIM * 4)
    tail = k.at(k.arg["tail"], d, 4)
    total = fold_group(k, source, tail, first, start, end)
    # Only the first group reads the carried sum, so it alone replaces it.
    kept = k.label("KEPT")
    k.jump(kept, k.pred("ne.u32", index, 0))
    k.store(tail, fold_group(k, source, tail, k.u("and.b32", k.u("sub.u32", end, 1), "0xfffffffc"), start, end))
    k.place(kept)
    k.leave(k.pred("gt.u32", k.u("add.u32", first, 4), end))

    value = normalize(k, k.f("mul.rn.f32", total, f32_literal(0.25)), d, lane)
    slot = k.sat(k.alloc("sbuf", IDX_DIM * 4), d, 4)
    k.store(slot, value, space="shared")
    k.barrier()
    rotates = k.pred("lt.u32", d, ROPE // 2)
    k.leave(k.both(k.pred("ge.u32", d, ROPE // 2), k.pred("lt.u32", d, ROPE)))
    second, done = k.f("mov.f32", ZERO), k.label("ROTATED")
    k.jump(done, "!" + rotates)
    freq, position, angle = k.reg("f64"), k.reg("f32"), k.reg("f32")
    k.emit(f"call ({freq}), rotary_frequency, ({k.arg['theta']}, {k.arg['rdim']}, {d})")
    k.emit(f"call ({position}), rotary_position, ({k.arg['mrope']}, {first}, {d})")
    k.emit(f"call ({angle}), rotary_angle, ({position}, {freq})")
    cos, sin = k.f("cos.approx.f32", angle), k.f("sin.approx.f32", angle)
    other = k.load(slot, ROPE * 2, "shared")
    k.into(second, "fma.rn.f32", value, sin, k.f("mul.rn.f32", other, cos))
    k.into(value, "fma.rn.f32", k.f("neg.f32", other), sin, k.f("mul.rn.f32", value, cos))
    k.place(done)
    out = k.at(k.arg["kcache"], k.u("mad.lo.u32", group, IDX_DIM, d), 2)
    store_half(k, out, value)
    store_half(k, out, second, ROPE, rotates)
    k.leave()
    return k


def zeroed_load(k, address, offset, valid):
    value = k.op("b32", "mov.b32", 0)
    k.into(value, "ld.global.nc.u32", mem(address, offset), when=valid)
    return value


def load_keys(k, first, limit, gid, quad):
    """B fragments of 32 key groups, held in registers for every query block."""
    keys = []
    for n in range(GROUPS // 8):
        group = k.u("add.u32", first, k.u("add.u32", gid, 8 * n))
        valid = k.pred("lt.u32", group, limit)
        row = k.at(k.at(k.arg["keys"], group, KEY_ROW), quad, 4)
        keys.append([[zeroed_load(k, row, 32 * s + o, valid) for o in (0, 16)] for s in range(8)])
    return keys


def score_tile(k, keys, row, top, bottom):
    accs = [[k.f("mov.f32", ZERO) for _ in range(4)] for _ in keys]
    for s in range(8):
        a = [zeroed_load(k, row, 32 * s + o, v) for o, v in
             ((0, top), (8 * KEY_ROW, bottom), (16, top), (8 * KEY_ROW + 16, bottom))]
        for acc, key in zip(accs, keys):
            k.into(vec(acc), "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32", vec(a), vec(key[s]), vec(acc))
    return accs


def reduce_tile(k, acc, scale, top, bottom):
    sums = []
    for i, value in enumerate(acc):
        value = k.f("max.f32", value, ZERO)
        for mask in (4, 8):
            value = k.f("add.f32", value, shuffle(k, value, mask))
        value = k.f("mul.rn.f32", value, scale)
        sums.append(k.f("selp.f32", value, ZERO, top if i < 2 else bottom))
    best = [k.f("max.f32", sums[i], sums[i + 2]) for i in range(2)]
    return [k.f("max.f32", v, shuffle(k, v, 16)) for v in best]


def visible_groups(k, block):
    return k.u("shr.u32", k.sat(k.arg["start"], block, 16), 2)


def score_block(k, keys, block, limit, first, lane, gid, quad, scale):
    token = k.u("shl.b32", block, 4)
    row = k.at(k.at(k.arg["q"], k.sat(gid, token, 4), KEY_ROW), quad, 4)
    token = k.u("add.u32", token, k.u("shr.u32", gid, 2))
    tiles = []
    for m in range(4):
        top = k.pred("lt.u32", k.u("add.u32", token, 4 * m), k.arg["B"])
        bottom = k.pred("lt.u32", k.u("add.u32", token, 4 * m + 2), k.arg["B"])
        accs = score_tile(k, keys, k.d("add.u64", row, 16 * m * KEY_ROW), top, bottom)
        tiles.append([reduce_tile(k, acc, scale, top, bottom) for acc in accs])
    out = k.at(k.arg["scores"], k.u("mad.lo.u32", block, k.arg["max_groups"], first), 4)
    out = k.at(out, quad, 8)
    for n in range(GROUPS // 8):
        for c in range(2):
            best = k.f("max.f32", k.f("max.f32", tiles[0][n][c], tiles[1][n][c]),
                       k.f("max.f32", tiles[2][n][c], tiles[3][n][c]))
            valid = k.both(k.pred("lt.u32", lane, 4),
                           k.pred("lt.u32", k.sat(k.u("add.u32", first, 8 * n + c), quad, 2), limit))
            k.store(out, best, 4 * (8 * n + c), when=valid)


def scorer(rounds):
    """Each warp scores `rounds` query blocks against keys the CTA reads once."""
    per_cta = rounds * WARPS
    k = Kernel(f"pf_qsa_score_{per_cta}",
               f"qsa_score_blocks_tc reusing 32 key groups over {per_cta} query blocks.\n"
               f"gridDim=(ceil(groups/32), ceil(B/{16 * per_cta})), blockDim=(32,{WARPS}).",
               pointers("q", "keys", "scores") + words("start", "B", "nh", "hd", "budget", "max_groups"))
    lane, warp = lane_id(k), k.u("mov.u32", "%tid.y")
    gid, quad = k.u("shr.u32", lane, 2), k.u("and.b32", lane, 3)
    first = k.u("shl.b32", k.u("mov.u32", "%ctaid.x"), 5)
    blocks = k.u("shr.u32", k.u("add.u32", k.arg["B"], 15), 4)
    begin = k.u("mul.lo.u32", k.u("mov.u32", "%ctaid.y"), per_cta)
    end = k.u("min.u32", k.u("add.u32", begin, per_cta), blocks)
    reach = visible_groups(k, k.u("sub.u32", end, 1))
    k.leave(k.pred("le.u32", reach, k.arg["budget"]))
    k.leave(k.pred("ge.u32", first, reach))
    scale = k.f("rsqrt.approx.f32", k.f("cvt.rn.f32.u32", k.arg["hd"]))
    keys = load_keys(k, first, reach, gid, quad)
    block, loop, skip = k.u("add.u32", begin, warp), k.label("BLOCK"), k.label("SKIP")
    k.place(loop)
    k.leave(k.pred("ge.u32", block, end))
    limit = visible_groups(k, block)
    k.jump(skip, k.pred("le.u32", limit, k.arg["budget"]))
    k.jump(skip, k.pred("ge.u32", first, limit))
    score_block(k, keys, block, limit, first, lane, gid, quad, scale)
    k.place(skip)
    k.into(block, "add.u32", block, WARPS)
    k.jump(loop)
    return k


def kernels():
    return [key_prep(), scorer(8)]
