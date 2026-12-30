"""Fused hyper-connection mixer and elementwise steps for the Flash Next shape."""

from ptx import (ONE, ZERO, Kernel, broadcast, butterfly, f32_literal, lane_id, load_q4, load_q8, mem, pointers,
                 q4_dot, quantize, sigmoid, silu, store_q8)

HIDDEN, STREAMS, LOWRANK, SHARED = 2560, 4, 320, 640
THREADS = 256


def inject_weight(k, inj, stream):
    logit = k.f("div.rn.f32", k.load(k.at(inj, stream, 4)), f32_literal(STREAMS))
    gate = sigmoid(k, logit)
    return k.f("add.f32", gate, gate)


def block_inverse_rms(k, total, dim, warps, tx, lane, scratch):
    """rmsnorm_zero_centered's reduction. Every warp repeats warp 0's tree."""
    butterfly(k, total)
    k.store(k.sat(scratch, k.u("shr.u32", tx, 5), 4), total, space="shared", when=k.pred("eq.u32", lane, 0))
    k.barrier()
    partial = k.f("mov.f32", ZERO)
    k.into(partial, "ld.shared.f32", mem(k.sat(scratch, lane, 4)), when=k.pred("lt.u32", lane, warps))
    partial = broadcast(k, butterfly(k, partial, start=warps // 2), 0)
    mean = k.f("div.rn.f32", partial, f32_literal(dim))
    return k.f("rsqrt.approx.f32", k.f("add.f32", mean, k.arg["eps"]))


def apply_injection(k, values, h, tx, stream):
    """h += weight * y, optionally after add_gated_vec(y, src, gate)."""
    done, plain = k.label("INJECTED"), k.label("PLAIN")
    k.jump(done, k.pred("eq.u64", k.arg["y"], 0))
    weight = inject_weight(k, k.arg["inj"], stream)
    y = k.at(k.arg["y"], tx, 4)
    updates = [k.load(y, i * THREADS * 4) for i in range(len(values))]
    k.jump(plain, k.pred("eq.u64", k.arg["src"], 0))
    gate = sigmoid(k, k.load(k.arg["gate"]))
    src = k.at(k.arg["src"], tx, 4)
    for i, update in enumerate(updates):
        k.into(update, "fma.rn.f32", gate, k.load(src, i * THREADS * 4), update)
    k.place(plain)
    for i, (value, update) in enumerate(zip(values, updates)):
        k.into(value, "fma.rn.f32", weight, update, value)
        k.store(h, value, i * THREADS * 4)
    k.place(done)


def norm_quant():
    k = Kernel("fast_norm_quant",
               "(add_gated_vec +) (hc_inject_streams +) rmsnorm_zero_centered + quantize_q8_0.\n"
               "y=0 skips injection, src=0 skips the gated add. gridDim=4, blockDim=256.",
               pointers("h", "w", "out", "xq", "xmeta", "y", "inj", "src", "gate") + [("f32", "eps")])
    tx, lane, stream = k.u("mov.u32", "%tid.x"), lane_id(k), k.u("mov.u32", "%ctaid.x")
    scratch = k.alloc("scratch", 32)
    index = k.u("mad.lo.u32", stream, HIDDEN, tx)
    h, w, out = (k.at(k.arg[n], index, 4) for n in ("h", "w", "out"))
    offsets = [i * THREADS * 4 for i in range(HIDDEN // THREADS)]
    values = [k.load(h, o) for o in offsets]
    weights = [k.load(w, o) for o in offsets]
    apply_injection(k, values, h, tx, stream)
    total = k.f("mov.f32", ZERO)
    for value in values:
        k.into(total, "fma.rn.f32", value, value, total)
    inverse = block_inverse_rms(k, total, HIDDEN, 8, tx, lane, scratch)
    first_block = k.u("shr.u32", index, 5)
    for i, (value, weight, o) in enumerate(zip(values, weights, offsets)):
        normed = k.f("mul.rn.f32", k.f("mul.rn.f32", value, inverse), k.f("add.f32", weight, ONE))
        k.store(out, normed, o)
        store_q8(k, k.u("add.u32", first_block, i * 8), lane, quantize(k, normed), k.arg["xq"], k.arg["xmeta"])
    k.leave()
    return k


def half_warp_sum(k, acc):
    """The full-warp tree of a row whose lanes 10..31 hold +0, inside 16 lanes."""
    return butterfly(k, k.f("add.f32", acc, ZERO), start=8)


def stage_lowrank(k, tid, lane, warps):
    blocks = LOWRANK // 32
    xq, xmeta = k.alloc("sxq", blocks * 32), k.alloc("smeta", blocks * 8)
    warp = k.u("shr.u32", tid, 5)
    leader = k.pred("eq.u32", k.u("mov.u32", "%ctaid.x"), 0)
    for first in range(0, blocks, warps):
        skip, local = k.label("STAGED"), k.label("LOCAL")
        block = k.u("add.u32", warp, first)
        k.jump(skip, k.pred("ge.u32", block, blocks))
        quantized = quantize(k, k.load(k.at(k.arg["lr"], k.u("mad.lo.u32", block, 32, lane), 4)))
        store_q8(k, block, lane, quantized, xq, xmeta, "shared")
        k.jump(local, "!" + leader)
        store_q8(k, block, lane, quantized, k.arg["xq"], k.arg["xmeta"])
        k.place(local)
        k.place(skip)
    k.barrier()
    return xq, xmeta


UP_WARPS, UP_COLUMNS = 8, 4


def up_mix():
    blocks = LOWRANK // 32
    k = Kernel("fast_up_mix",
               "quantize_q8_0 of the 320-wide mixer state + hc_up_mix_dp4a.\n"
               f"Each half warp owns one stream. gridDim={HIDDEN // (UP_WARPS * UP_COLUMNS)}, "
               f"blockDim={UP_WARPS * 32}. Also leaves the output quantized in xq and xmeta.",
               pointers("wq", "ws", "lr", "xq", "xmeta", "hnorm", "out"))
    tid, lane = k.u("mov.u32", "%tid.x"), lane_id(k)
    half, slot = k.u("shr.u32", lane, 4), k.u("and.b32", lane, 15)
    active = k.pred("lt.u32", slot, blocks)
    safe = k.u("min.u32", slot, blocks - 1)
    warp = k.u("mad.lo.u32", k.u("mov.u32", "%ctaid.x"), UP_WARPS, k.u("shr.u32", tid, 5))
    column = k.u("mul.lo.u32", warp, UP_COLUMNS)
    # Stream s, column c sits at row s*HIDDEN + c; each half warp takes s=half and s=half+2.
    row = k.u("mad.lo.u32", half, HIDDEN, column)
    first = k.u("mad.lo.u32", row, blocks, safe)
    wq, ws, hn = k.at(k.arg["wq"], first, 16), k.at(k.arg["ws"], first, 2), k.at(k.arg["hnorm"], row, 4)
    cells = [(c, pair) for c in range(UP_COLUMNS) for pair in (0, 1)]
    rows = [pair * 2 * HIDDEN + c for c, pair in cells]
    weights = [load_q4(k, wq, ws, r * blocks) for r in rows]
    norms = [k.load(hn, r * 4) for r in rows]
    xq, xmeta = stage_lowrank(k, tid, lane, UP_WARPS)
    activation = load_q8(k, k.sat(xq, safe, 32), k.sat(xmeta, safe, 8), space="shared")
    gates = []
    for weight in weights:
        scaled, sw = q4_dot(k, weight, activation)
        acc = k.f("selp.f32", k.f("fma.rn.f32", scaled, sw, ZERO), ZERO, active)
        gates.append(sigmoid(k, half_warp_sum(k, acc)))
    leader = k.pred("eq.u32", lane, 0)
    out = k.at(k.arg["out"], column, 4)
    mixed = k.alloc("smix", 32 * 4)
    local_mix = k.sat(mixed, k.u("and.b32", column, 31), 4)
    for c in range(UP_COLUMNS):
        mix = k.f("mov.f32", ZERO)
        for pair in (0, 1):
            i = c * 2 + pair
            other_gate = k.f("shfl.sync.idx.b32", gates[i], 16, 31, "0xffffffff")
            other_norm = k.f("shfl.sync.idx.b32", norms[i], 16, 31, "0xffffffff")
            k.into(mix, "fma.rn.f32", gates[i], norms[i], mix)
            k.into(mix, "fma.rn.f32", other_gate, other_norm, mix)
        value = k.f("div.rn.f32", mix, f32_literal(STREAMS))
        k.store(out, value, c * 4, when=leader)
        k.store(local_mix, value, c * 4, space="shared", when=leader)
    k.barrier()
    k.leave(k.pred("ge.u32", tid, 32))
    store_q8(k, k.u("mov.u32", "%ctaid.x"), lane, quantize(k, k.load(k.sat(mixed, lane, 4), space="shared")),
             k.arg["xq"], k.arg["xmeta"])
    k.leave()
    return k


def swiglu_quant():
    k = Kernel("fast_swiglu_quant", "swiglu_vec + quantize_q8_0 for 640 values. gridDim=20, blockDim=32.",
               pointers("gu", "out", "xq", "xmeta"))
    lane, block = lane_id(k), k.u("mov.u32", "%ctaid.x")
    index = k.u("mad.lo.u32", block, 32, lane)
    gu = k.at(k.arg["gu"], index, 4)
    value = k.f("mul.rn.f32", silu(k, k.load(gu)), k.load(gu, SHARED * 4))
    k.store(k.at(k.arg["out"], index, 4), value)
    store_q8(k, block, lane, quantize(k, value), k.arg["xq"], k.arg["xmeta"])
    k.leave()
    return k


def kernels():
    return [norm_quant(), up_mix(), swiglu_quant()]
