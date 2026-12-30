"""Gated DeltaNet decode steps for the Flash Next shape."""

from mixer import block_inverse_rms
from ptx import (LOG2E, ONE, ZERO, Kernel, butterfly, lane_id, pointers, quantize, sigmoid,
                 silu, store_q8, words)

K_HEADS, V_HEADS, DIM = 16, 48, 128
BATCH = 32


def exp(k, value):
    return k.f("ex2.approx.f32", k.f("mul.rn.f32", value, LOG2E))


def inverse_l2(k, parts):
    total = None
    for part in parts:
        norm = butterfly(k, k.f("mul.rn.f32", part, part))
        total = norm if total is None else k.f("add.f32", total, norm)
    return k.f("rsqrt.approx.f32", k.f("add.f32", total, "0f358637BD"))


def share(k, name, parts, scale, lane):
    base = k.alloc(name, DIM * 4)
    mine = k.sat(base, lane, 4)
    for i, part in enumerate(parts):
        k.store(mine, k.f("mul.rn.f32", part, scale), i * 128, space="shared")
    return base


def decay_of(k, a, alog, dt):
    power = exp(k, k.f("add.f32", a, dt))
    softplus = k.f("mul.rn.f32", k.f("lg2.approx.f32", k.f("add.f32", power, ONE)), "0f3F317218")
    return exp(k, k.f("mul.rn.f32", k.f("neg.f32", exp(k, alog)), softplus))


def shared_rows(k, base, start):
    rows = []
    for i in range(start, start + BATCH, 4):
        rows += k.load_vec(base, 4, i * 4, "shared")
    return rows


def deltanet():
    k = Kernel("fast_deltanet", "deltanet_step with one warp per 32 state columns. "
               "gridDim=(48,4), blockDim=32.",
               pointers("qkv", "a", "b", "alog", "dt", "state", "out") + words("nkh", "nvh", "hd"))
    lane, head, part = lane_id(k), k.u("mov.u32", "%ctaid.x"), k.u("mov.u32", "%ctaid.y")
    column = k.u("mad.lo.u32", part, 32, lane)
    state = k.at(k.arg["state"], k.u("mad.lo.u32", head, DIM * DIM, column), 4)
    stride = DIM * 4
    early = [k.load(state, i * stride) for i in range(BATCH)]
    qkv = k.at(k.arg["qkv"], k.u("mad.lo.u32", k.u("div.u32", head, V_HEADS // K_HEADS), DIM, lane), 4)
    q = [k.load(qkv, i * 128) for i in range(4)]
    key = [k.load(qkv, K_HEADS * DIM * 4 + i * 128) for i in range(4)]
    index = k.u("mad.lo.u32", head, DIM, column)
    v = k.load(k.at(k.arg["qkv"], index, 4), 2 * K_HEADS * DIM * 4)
    a, b, alog, dt = (k.load(k.at(k.arg[n], head, 4)) for n in ("a", "b", "alog", "dt"))
    q_scale = k.f("mul.rn.f32", inverse_l2(k, q), k.f("rsqrt.approx.f32", k.f("cvt.rn.f32.u32", k.arg["hd"])))
    sq, sk = share(k, "sq", q, q_scale, lane), share(k, "sk", key, inverse_l2(k, key), lane)
    k.emit("bar.warp.sync 0xffffffff")
    beta, decay = sigmoid(k, b), decay_of(k, a, alog, dt)

    memory = k.f("mov.f32", ZERO)
    for start in range(0, DIM, BATCH):
        cells = early if start == 0 else [k.load(state, (start + i) * stride) for i in range(BATCH)]
        for cell, kk in zip(cells, shared_rows(k, sk, start)):
            k.into(memory, "fma.rn.f32", cell, kk, memory)
    delta = k.f("mul.rn.f32", k.f("sub.f32", v, k.f("mul.rn.f32", memory, decay)), beta)

    out = k.f("mov.f32", ZERO)
    for start in range(0, DIM, BATCH):
        cells = early if start == 0 else [k.load(state, (start + i) * stride) for i in range(BATCH)]
        for i, (cell, kk, qq) in enumerate(zip(cells, shared_rows(k, sk, start), shared_rows(k, sq, start))):
            updated = k.f("fma.rn.f32", kk, delta, k.f("mul.rn.f32", cell, decay))
            k.store(state, updated, (start + i) * stride)
            k.into(out, "fma.rn.f32", updated, qq, out)
    k.store(k.at(k.arg["out"], index, 4), out)
    k.leave()
    return k


def conv():
    k = Kernel("fast_conv", "conv1d_silu_step for four taps without dilation.",
               pointers("x", "state", "w", "out") + words("dim", "ksize", "dil"))
    c = k.u("mad.lo.u32", k.u("mov.u32", "%ctaid.x"), 256, k.u("mov.u32", "%tid.x"))
    k.leave(k.pred("ge.u32", c, k.arg["dim"]))
    state = k.at(k.arg["state"], c, 12)
    x = k.load(k.at(k.arg["x"], c, 4))
    w = k.load_vec(k.at(k.arg["w"], c, 16), 4)
    past = [k.load(state, i * 4) for i in range(3)]
    acc = k.f("mul.rn.f32", x, w[3])
    for value, weight in zip(past, w):
        k.into(acc, "fma.rn.f32", value, weight, acc)
    for i, value in enumerate(past[1:] + [x]):
        k.store(state, value, i * 4)
    k.store(k.at(k.arg["out"], c, 4), silu(k, acc))
    k.leave()
    return k


def gated_norm_quant():
    k = Kernel("fast_gated_norm_quant", "rmsnorm_gated_sigmoid + quantize_q8_0. gridDim=48, blockDim=128.",
               pointers("x", "gate", "w", "out", "xq", "xmeta") + [("f32", "eps")])
    tx, lane = k.u("mov.u32", "%tid.x"), lane_id(k)
    scratch = k.alloc("scratch", 16)
    index = k.u("mad.lo.u32", k.u("mov.u32", "%ctaid.x"), DIM, tx)
    x, gate, w = k.load(k.at(k.arg["x"], index, 4)), k.load(k.at(k.arg["gate"], index, 4)), \
        k.load(k.at(k.arg["w"], tx, 4))
    inverse = block_inverse_rms(k, k.f("fma.rn.f32", x, x, ZERO), DIM, 4, tx, lane, scratch)
    value = k.f("mul.rn.f32", k.f("mul.rn.f32", k.f("mul.rn.f32", x, inverse), w), sigmoid(k, gate))
    k.store(k.at(k.arg["out"], index, 4), value)
    store_q8(k, k.u("shr.u32", index, 5), lane, quantize(k, value), k.arg["xq"], k.arg["xmeta"])
    k.leave()
    return k


def kernels():
    return [deltanet(), conv(), gated_norm_quant()]
