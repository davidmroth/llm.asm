"""Sparse attention decode steps for the Flash Next shape."""

from ptx import (LOG2E, ONE, ZERO, Kernel, broadcast, butterfly, f32_literal, lane_id, mem, pointers,
                 sigmoid, vec, words)

HEADS, KV_HEADS, DIM, SPLITS = 24, 2, 256, 32
IDX_HEADS, IDX_DIM, ROPE = 4, 128, 64
LOWEST = "0fFF7FFFFF"
SCORE_BATCH = 4
GROUP = HEADS // KV_HEADS
STAGE_TILES = 24
ROW, SCALE_ROW = DIM // 2 * KV_HEADS, DIM // 32 * 2 * KV_HEADS


def exp(k, value):
    return k.f("ex2.approx.f32", k.f("mul.rn.f32", value, LOG2E))


def indexer_prep():
    k = Kernel("fast_qsa_prep", "qsa_indexer_prep with one CTA per query head and one for the key.\n"
               "gridDim=5, blockDim=128.",
               pointers("qk", "qln", "kln", "qout", "tail", "kcache", "pos") +
               words("nh", "hd", "rdim") + [("f32", "theta"), ("f32", "eps")] + pointers("mrope"))
    d, lane, head = k.u("mov.u32", "%tid.x"), lane_id(k), k.u("mov.u32", "%ctaid.x")
    buffer, sums = k.alloc("sbuf", IDX_DIM * 4), k.alloc("sred", 16)
    pos = k.load(k.arg["pos"], kind="u32")
    is_key = k.pred("eq.u32", head, IDX_HEADS)
    rotates = k.pred("lt.u32", d, ROPE // 2)
    index = k.u("mad.lo.u32", head, IDX_DIM, d)
    value = k.load(k.at(k.arg["qk"], index, 4))
    weight = k.load(k.at(k.d("selp.u64", k.arg["kln"], k.arg["qln"], is_key), d, 4))
    slot = k.u("mov.u32", pos)
    ready = k.label("READY")
    k.jump(ready, "!" + is_key)
    rem, tail = k.u("and.b32", pos, 3), k.at(k.arg["tail"], d, 4)
    carried = k.pred("ne.u32", rem, 0)
    previous = k.op("f32", "ld.global.f32", mem(tail), when=carried)
    k.into(value, "add.f32", value, previous, when=carried)
    k.store(tail, value)
    k.leave(k.pred("ne.u32", rem, 3))
    k.into(value, "mul.rn.f32", value, f32_literal(0.25))
    k.into(slot, "sub.u32", pos, 3)
    k.place(ready)

    total = butterfly(k, k.f("mul.rn.f32", value, value))
    k.store(k.sat(sums, k.u("shr.u32", d, 5), 4), total, space="shared", when=k.pred("eq.u32", lane, 0))
    k.barrier()
    parts = k.load_vec(sums, 4, space="shared")
    total = parts[0]
    for part in parts[1:]:
        total = k.f("add.f32", total, part)
    mean = k.f("div.rn.f32", total, k.f("cvt.rn.f32.u32", k.arg["hd"]))
    inverse = k.f("rsqrt.approx.f32", k.f("add.f32", mean, k.arg["eps"]))
    k.into(value, "mul.rn.f32", k.f("mul.rn.f32", value, inverse), k.f("add.f32", weight, ONE))
    k.store(k.sat(buffer, d, 4), value, space="shared")
    k.barrier()
    k.leave(k.both(k.pred("ge.u32", d, ROPE // 2), k.pred("lt.u32", d, ROPE)))

    second, done = k.f("mov.f32", ZERO), k.label("ROTATED")
    k.jump(done, "!" + rotates)
    freq, position, angle = k.reg("f64"), k.reg("f32"), k.reg("f32")
    k.emit(f"call ({freq}), rotary_frequency, ({k.arg['theta']}, {k.arg['rdim']}, {d})")
    k.emit(f"call ({position}), rotary_position, ({k.arg['mrope']}, {slot}, {d})")
    k.emit(f"call ({angle}), rotary_angle, ({position}, {freq})")
    cos, sin = k.f("cos.approx.f32", angle), k.f("sin.approx.f32", angle)
    other = k.load(k.sat(buffer, d, 4), ROPE * 2, "shared")
    k.into(second, "fma.rn.f32", value, sin, k.f("mul.rn.f32", other, cos))
    k.into(value, "fma.rn.f32", k.f("neg.f32", other), sin, k.f("mul.rn.f32", value, cos))
    k.place(done)

    store_key = k.label("KEY")
    k.jump(store_key, is_key)
    out = k.at(k.arg["qout"], index, 4)
    k.store(out, value)
    k.store(out, second, ROPE * 2, when=rotates)
    k.leave()
    k.place(store_key)
    out = k.at(k.arg["kcache"], k.u("mad.lo.u32", k.u("shr.u32", pos, 2), IDX_DIM, d), 2)
    k.store(out, k.op("b16", "cvt.rn.f16.f32", value), kind="b16")
    k.store(out, k.op("b16", "cvt.rn.f16.f32", second), ROPE, kind="b16", when=rotates)
    k.leave()
    return k


def reduce_scatter4(k, dots, lane):
    """Four butterfly sums with fewer shuffles. Lane 0, 8, 16, 24 end with dots 0..3.

    Each step keeps the pair (own, partner) of the reference tree. Addition is
    commutative, so swapping operands does not change the result.
    """
    upper = k.pred("ne.u32", k.u("and.b32", lane, 16), 0)
    kept = []
    for low, high in ((dots[0], dots[2]), (dots[1], dots[3])):
        send = k.f("selp.f32", low, high, upper)
        keep = k.f("selp.f32", high, low, upper)
        kept.append(k.f("add.f32", keep, k.f("shfl.sync.bfly.b32", send, 16, 31, "0xffffffff")))
    upper = k.pred("ne.u32", k.u("and.b32", lane, 8), 0)
    send = k.f("selp.f32", kept[0], kept[1], upper)
    keep = k.f("selp.f32", kept[1], kept[0], upper)
    total = k.f("add.f32", keep, k.f("shfl.sync.bfly.b32", send, 8, 31, "0xffffffff"))
    return butterfly(k, total, start=4)


def qsa_score():
    k = Kernel("fast_qsa_score", "qsa_score_groups for 4x128 with queries held in registers.\n"
               "gridDim=any, blockDim=256.",
               pointers("q", "kcache", "scores", "pos") + words("nh", "hd", "budget"))
    groups = k.u("shr.u32", k.u("add.u32", k.load(k.arg["pos"], kind="u32"), 1), 2)
    k.leave(k.pred("le.u32", groups, k.arg["budget"]))
    lane = lane_id(k)
    group = k.u("mad.lo.u32", k.u("mov.u32", "%ctaid.x"), 8, k.u("shr.u32", k.u("mov.u32", "%tid.x"), 5))
    k.leave(k.pred("ge.u32", group, groups))
    stride = k.u("shl.b32", k.u("mov.u32", "%nctaid.x"), 3)
    qbase = k.at(k.arg["q"], lane, 4)
    q = [[k.load(qbase, (h * IDX_DIM + i * 32) * 4, "global.nc") for i in range(4)] for h in range(IDX_HEADS)]
    scale = k.f("rsqrt.approx.f32", k.f("cvt.rn.f32.u32", k.arg["hd"]))
    kbase = k.at(k.arg["kcache"], lane, 2)
    last, leader = k.u("sub.u32", groups, 1), k.pred("eq.u32", lane, 0)
    loop = k.label("GROUP")
    k.place(loop)
    # Several groups are requested together to hide the latency of remote memory.
    batch = [k.u("add.u32", group, k.u("mul.lo.u32", stride, j)) for j in range(SCORE_BATCH)]
    rows = [k.at(kbase, k.u("min.u32", g, last), IDX_DIM * 2) for g in batch]
    loaded = [[k.load(row, i * 64, "global.nc", "b16") for i in range(4)] for row in rows]
    for g, halves in zip(batch, loaded):
        dots = [k.f("mov.f32", ZERO) for _ in range(IDX_HEADS)]
        for i, half in enumerate(halves):
            key = k.f("cvt.f32.f16", half)
            for h, dot in enumerate(dots):
                k.into(dot, "fma.rn.f32", q[h][i], key, dot)
        clipped = k.f("max.f32", reduce_scatter4(k, dots, lane), ZERO)
        score = clipped
        for h in range(1, IDX_HEADS):
            score = k.f("add.f32", score, broadcast(k, clipped, h * 8))
        k.store(k.at(k.arg["scores"], g, 4), k.f("mul.rn.f32", score, scale),
                when=k.both(leader, k.pred("lt.u32", g, groups)))
    k.into(group, "mad.lo.u32", stride, SCORE_BATCH, group)
    k.jump(loop, k.pred("lt.u32", group, groups))
    k.leave()
    return k


def nibbles(k, word):
    """Eight exact floats nibble-8, built through the 2^23 mantissa trick."""
    values = []
    for i in range(8):
        nibble = k.op("b32", "bfe.u32", word, i * 4, 4)
        biased = k.f("mov.b32", k.op("b32", "or.b32", nibble, "0x4B000000"))
        values.append(k.f("sub.rn.f32", biased, f32_literal(8388616.0)))
    return values


def split_range(k, split):
    """Token range of one split, as gqa_q4_sparse_splitk computes it."""
    seq = k.u("add.u32", k.load(k.arg["pos"], kind="u32"), 1)
    groups = k.u("shr.u32", seq, 2)
    sparse = k.both(k.pred("ne.u64", k.arg["topk"], 0), k.pred("gt.u32", groups, k.arg["budget"]))
    chosen = k.u("shl.b32", k.arg["budget"], 2)
    count = k.u("selp.u32", k.u("add.u32", chosen, k.u("and.b32", seq, 3)), seq, sparse)
    per_split = k.u("shr.u32", k.u("add.u32", k.u("shr.u32", k.u("add.u32", count, 3), 2), SPLITS - 1), 5)
    width = k.u("shl.b32", per_split, 2)
    start = k.u("mul.lo.u32", split, width)
    end = k.u("min.u32", k.u("add.u32", start, width), count)
    return start, end, sparse, chosen, k.u("shl.b32", groups, 2)


def tile_token(k, it, sparse, chosen, tail_start):
    token, done, tail = k.u("mov.u32", it), k.label("TOKEN"), k.label("TAILTOKEN")
    k.jump(done, "!" + sparse)
    k.jump(tail, k.pred("ge.u32", it, chosen))
    k.into(token, "shl.b32", k.load(k.at(k.arg["topk"], it, 1), space="global.nc", kind="u32"), 2)
    k.jump(done)
    k.place(tail)
    k.into(token, "mov.u32", tail_start)
    k.place(done)
    return token


def load_tile(k, bases, token, valid):
    """Load up to four tokens. `valid` holds a predicate per token."""
    kq, ks, vq, vs = bases
    row = DIM // 2 * KV_HEADS
    scale_row = DIM // 32 * 2 * KV_HEADS
    kq, vq = k.at(kq, token, row), k.at(vq, token, row)
    ks, vs = k.at(ks, token, scale_row), k.at(vs, token, scale_row)
    return [(k.op("b32", "ld.global.nc.u32", mem(kq, m * row), when=valid[m]),
             k.op("b32", "ld.global.nc.u32", mem(vq, m * row), when=valid[m]),
             k.op("b16", "ld.global.nc.b16", mem(ks, m * scale_row), when=valid[m]),
             k.op("b16", "ld.global.nc.b16", mem(vs, m * scale_row), when=valid[m])) for m in range(4)]


def attend(k, q, tile, valid, scale, state):
    peak, total, acc = state
    dots = []
    for kw, _, ks, _ in tile:
        dot = k.f("mov.f32", ZERO)
        for key, query in zip(nibbles(k, kw), q):
            k.into(dot, "fma.rn.f32", key, query, dot)
        dots.append(k.f("mul.rn.f32", dot, k.f("cvt.f32.f16", ks)))
    for mask in (16, 8, 4, 2, 1):
        partners = [k.f("shfl.sync.bfly.b32", dot, mask, 31, "0xffffffff") for dot in dots]
        for dot, partner in zip(dots, partners):
            k.into(dot, "add.f32", dot, partner)
    done = k.label("ATTENDED")
    for dot, (_, vw, _, vs), ok in zip(dots, tile, valid):
        if ok:
            k.jump(done, "!" + ok)
        score = k.f("mul.rn.f32", dot, scale)
        new_peak = k.f("max.f32", peak, score)
        alpha, weight = exp(k, k.f("sub.f32", peak, new_peak)), exp(k, k.f("sub.f32", score, new_peak))
        k.into(total, "fma.rn.f32", total, alpha, weight)
        k.into(peak, "mov.f32", new_peak)
        scaled = k.f("mul.rn.f32", weight, k.f("cvt.f32.f16", vs))
        for a, value in zip(acc, nibbles(k, vw)):
            k.into(a, "fma.rn.f32", value, scaled, k.f("mul.rn.f32", a, alpha))
    k.place(done)


SPLITK_PARAMS = pointers("q", "kq", "ks", "vq", "vs", "topk", "po", "pml", "pos") + \
    words("nh", "nkvh", "hd", "budget", "nsplits")


def open_split(k, lane, head, split):
    """Start one head's accumulation, leaving early when the split is empty."""
    span = split_range(k, split)
    cell = k.u("mad.lo.u32", split, HEADS, head)
    stats = k.at(k.arg["pml"], cell, 8)
    leader = k.pred("eq.u32", lane, 0)
    peak, total = k.f("mov.f32", LOWEST), k.f("mov.f32", ZERO)
    run = k.label("RUN")
    k.jump(run, k.pred("lt.u32", span[0], span[1]))
    k.store(stats, vec([peak, total]), kind="v2.f32", when=leader)
    k.leave()
    k.place(run)
    scale = k.f("rsqrt.approx.f32", k.f("cvt.rn.f32.u32", k.arg["hd"]))
    qbase = k.at(k.arg["q"], k.u("mad.lo.u32", head, 32, lane), 32)
    q = k.load_vec(qbase, 4, 0, "global.nc") + k.load_vec(qbase, 4, 16, "global.nc")
    state = (peak, total, [k.f("mov.f32", ZERO) for _ in range(8)])

    def close():
        k.store(stats, vec([peak, total]), kind="v2.f32", when=leader)
        out = k.at(k.arg["po"], k.u("mad.lo.u32", cell, 32, lane), 32)
        k.store(out, vec(state[2][:4]), kind="v4.f32")
        k.store(out, vec(state[2][4:]), 16, kind="v4.f32")
        k.leave()
    return span, q, scale, state, close


def attend_tile(k, q, load, start, end, scale, state):
    partial, done = k.label("PARTIAL"), k.label("TILEEND")
    k.jump(partial, k.pred("gt.u32", k.u("add.u32", start, 4), end))
    attend(k, q, load([None] * 4), [None] * 4, scale, state)
    k.jump(done)
    k.place(partial)
    valid = [k.pred("lt.u32", k.u("add.u32", start, m), end) for m in range(4)]
    attend(k, q, load(valid), valid, scale, state)
    k.place(done)


def splitk():
    k = Kernel("fast_splitk", "gqa_q4_sparse_splitk with one independent warp per query head.\n"
               "gridDim=(24,32), blockDim=32.", SPLITK_PARAMS)
    lane, head, split = lane_id(k), k.u("mov.u32", "%ctaid.x"), k.u("mov.u32", "%ctaid.y")
    (start, end, sparse, chosen, tail_start), q, scale, state, close = open_split(k, lane, head, split)
    kv = k.u("div.u32", head, GROUP)
    word = k.u("mad.lo.u32", kv, DIM // 8, lane)
    block = k.u("mad.lo.u32", kv, DIM // 32, k.u("shr.u32", lane, 2))
    bases = (k.at(k.arg["kq"], word, 4), k.at(k.arg["ks"], block, 2),
             k.at(k.arg["vq"], word, 4), k.at(k.arg["vs"], block, 2))
    loop = k.label("TILE")
    k.place(loop)
    token = tile_token(k, start, sparse, chosen, tail_start)
    attend_tile(k, q, lambda valid: load_tile(k, bases, token, valid), start, end, scale, state)
    k.into(start, "add.u32", start, 4)
    k.jump(loop, k.pred("lt.u32", start, end))
    close()
    return k


# Per staged token: 128 key bytes, 128 value bytes, 16 + 16 scale bytes.
STAGED = 288


def stage_tiles(k, stage, kv, thread, start, end, sparse, chosen, tail_start):
    """Copy up to STAGE_TILES tiles once, with one 16-byte load per thread and piece."""
    pieces = STAGE_TILES * 4 * (STAGED // 16)
    threads = GROUP * 32
    pending = []
    for first in range(0, pieces, threads):
        piece = k.u("add.u32", thread, first)
        safe = k.u("min.u32", piece, pieces - 1)
        token_index, part = k.u("div.u32", safe, 18), k.u("rem.u32", safe, 18)
        it = k.u("add.u32", start, k.u("and.b32", token_index, "0xfffffffc"))
        inside = k.both(k.pred("lt.u32", piece, pieces), k.pred("lt.u32", it, end))
        skip = k.label("SKIP")
        regs = k.regs("b32", 4)
        k.jump(skip, "!" + inside)
        token = k.u("add.u32", tile_token(k, it, sparse, chosen, tail_start), k.u("and.b32", token_index, 3))
        is_value, is_scale = k.pred("ge.u32", part, 8), k.pred("ge.u32", part, 16)
        words_base = k.d("selp.u64", k.arg["vq"], k.arg["kq"], is_value)
        words_at = k.at(k.at(words_base, token, ROW), k.u("mad.lo.u32", kv, 8, k.u("and.b32", part, 7)), 16)
        scales_base = k.d("selp.u64", k.arg["vs"], k.arg["ks"], k.pred("eq.u32", part, 17))
        scales_at = k.at(k.at(scales_base, token, SCALE_ROW), kv, 16)
        k.into(vec(regs), "ld.global.nc.v4.u32", mem(k.d("selp.u64", scales_at, words_at, is_scale)))
        k.place(skip)
        pending.append((inside, piece, regs))
    for inside, piece, regs in pending:
        k.store(k.sat(stage, piece, 16), vec(regs), space="shared", kind="v4.u32", when=inside)
    k.barrier()


def staged_tile(k, base, lane):
    word, block = k.sat(base, lane, 4), k.sat(base, k.u("shr.u32", lane, 2), 2)
    return [(k.load(word, m * STAGED, "shared", "b32"), k.load(word, m * STAGED + 128, "shared", "b32"),
             k.load(block, m * STAGED + 256, "shared", "b16"), k.load(block, m * STAGED + 272, "shared", "b16"))
            for m in range(4)]


def splitk_shared():
    k = Kernel("fast_splitk_shared", "gqa_q4_sparse_splitk that reads each key and value once for all "
               f"{GROUP} heads sharing it.\nFor memory on another card. gridDim=(2,32), blockDim=(32,{GROUP}).",
               SPLITK_PARAMS)
    lane, warp = lane_id(k), k.u("mov.u32", "%tid.y")
    kv, split = k.u("mov.u32", "%ctaid.x"), k.u("mov.u32", "%ctaid.y")
    stage = k.alloc("stage", STAGE_TILES * 4 * STAGED)
    head = k.u("mad.lo.u32", kv, GROUP, warp)
    (start, end, sparse, chosen, tail_start), q, scale, state, close = open_split(k, lane, head, split)
    thread = k.u("mad.lo.u32", warp, 32, lane)
    chunk, loop = k.label("CHUNK"), k.label("TILE")
    k.place(chunk)
    stage_tiles(k, stage, kv, thread, start, end, sparse, chosen, tail_start)
    limit = k.u("min.u32", k.u("add.u32", start, STAGE_TILES * 4), end)
    base = k.u("mov.u32", stage)
    k.place(loop)
    attend_tile(k, q, lambda valid: staged_tile(k, base, lane), start, limit, scale, state)
    k.into(start, "add.u32", start, 4)
    k.into(base, "add.u32", base, 4 * STAGED)
    k.jump(loop, k.pred("lt.u32", start, limit))
    k.barrier()
    k.jump(chunk, k.pred("lt.u32", start, end))
    close()
    return k


def reduce():
    k = Kernel("fast_reduce", "gqa_q4_splitk_reduce spread over four CTAs per head.\n"
               "gridDim=(24,4), blockDim=64.",
               pointers("po", "pml", "gate", "out") + words("nh", "hd", "nsplits"))
    lane, head = lane_id(k), k.u("mov.u32", "%ctaid.x")
    d = k.u("mad.lo.u32", k.u("mov.u32", "%ctaid.y"), 64, k.u("mov.u32", "%tid.x"))
    index = k.u("mad.lo.u32", head, DIM, d)
    base = k.at(k.arg["po"], index, 4)
    parts = [k.load(base, s * HEADS * DIM * 4) for s in range(SPLITS)]
    gate = k.load(k.at(k.arg["gate"], index, 4))
    peak, total = k.load_vec(k.at(k.arg["pml"], k.u("mad.lo.u32", lane, HEADS, head), 8), 2)
    empty = k.pred("le.f32", total, ZERO)
    k.into(peak, "mov.f32", LOWEST, when=empty)
    highest = butterfly(k, k.f("mov.f32", peak), "max.f32")
    weight = exp(k, k.f("sub.f32", peak, highest))
    k.into(weight, "mov.f32", ZERO, when=empty)
    inverse = k.f("div.rn.f32", ONE, butterfly(k, k.f("mul.rn.f32", weight, total)))
    acc = k.f("mov.f32", ZERO)
    for s, part in enumerate(parts):
        w = broadcast(k, weight, s)
        k.into(acc, "fma.rn.f32", w, part, acc, when=k.pred("neu.f32", w, ZERO))
    value = k.f("mul.rn.f32", k.f("mul.rn.f32", acc, inverse), sigmoid(k, gate))
    k.store(k.at(k.arg["out"], index, 4), value)
    k.leave()
    return k


def kernels():
    return [indexer_prep(), qsa_score(), splitk(), splitk_shared(), reduce()]
