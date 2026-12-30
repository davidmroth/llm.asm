"""Reference launch sequences, as engine_decode.inc issues them, for each speedup."""

from functools import lru_cache

import numpy as np

from cuda_harness import f32, null_pointer, u32
from exact_compare import Case, Ref, Step, activations, q4_weights

GEMV, HC, LINEAR = ("gemv_q4_0.ptx",), ("hyperconnection.ptx",), ("deltanet.ptx",)
MOE, ATTN = ("moe.ptx",), ("rotary.ptx", "attention.ptx")
HIDDEN, STREAMS, LOWRANK, INTER = 2560, 4, 320, 640
WIDE = HIDDEN * STREAMS
EPS = f32(1e-6)


@lru_cache(maxsize=None)
def cached_q4(blocks):
    return tuple(a.tobytes() for a in q4_weights(np.random.default_rng(blocks), blocks))


@lru_cache(maxsize=None)
def cached_f32(count):
    return activations(np.random.default_rng(count), count, scale=0.05).tobytes()


class Builder:
    def __init__(self, name, profile, seed=7):
        self.case = Case(f"{name}/{profile}")
        self.profile = profile
        self.rng = np.random.default_rng(seed)
        self.inject = None
        self.remote = False

    def values(self, count, scale=1.0):
        return activations(self.rng, count, self.profile, scale)

    def input(self, name, count, scale=1.0):
        return self.case.input(name, self.values(count, scale))

    def out(self, name, count):
        return self.case.output(name, count * 4)

    def raw(self, name, data):
        self.case.buffers[name] = data
        return Ref(name)

    def q4(self, name, blocks):
        nibbles, scales = cached_q4(blocks)
        return self.raw(name + ".q", nibbles), self.raw(name + ".s", scales)

    def add(self, module, kernel, grid, block, *args):
        step = Step(module, kernel, grid, block, args)
        self.case.reference.append(step)
        return step

    def q8(self, name, count):
        return self.case.output(name + ".xq", count), self.case.output(name + ".xm", count // 4)

    def quant(self, x, q8, count):
        self.add(GEMV, "quantize_q8_0", (count // 32,), (32,), x, *q8)

    def gemv(self, name, q8, rows, columns):
        y = self.out(name, rows)
        self.add(GEMV, "gemv_q4_0_dp4a", ((rows + 3) // 4,), (32, 4), *self.q4(name, rows * columns // 32),
                 *q8, y, u32(rows), u32(columns // 32))
        return y

    def gemv_f32(self, name, x, rows, columns):
        y = self.out(name, rows)
        self.add(HC, "gemv_f32", ((rows + 3) // 4,), (32, 4), self.raw(name + ".w", cached_f32(rows * columns)),
                 x, y, u32(rows), u32(columns))
        return y


def project(b):
    x, q8 = b.input("x", HIDDEN), b.q8("x", HIDDEN)
    b.quant(x, q8, HIDDEN)
    b.gemv("big", q8, 4096, HIDDEN)
    b.gemv("small", q8, 512, HIDDEN)
    b.gemv_f32("a", x, 48, HIDDEN)
    b.gemv_f32("g", x, 1, HIDDEN)


def project_f32(b):
    b.gemv_f32("scores", b.input("x", HIDDEN), 512, HIDDEN)


def project_wide(b):
    x, q8 = b.input("x", 6144), b.q8("x", 6144)
    b.quant(x, q8, 6144)
    b.gemv("o", q8, HIDDEN, 6144)


def project_narrow(b):
    x, q8 = b.input("x", INTER), b.q8("x", INTER)
    b.quant(x, q8, INTER)
    b.gemv("d", q8, HIDDEN, INTER)


def mixer_steps(b, h, inject=True):
    normed, q8 = b.out("hnorm", WIDE), b.q8("m", WIDE)
    low, x = b.out("low", LOWRANK), b.out("x", HIDDEN)
    b.add(HC, "rmsnorm_zero_centered", (STREAMS,), (256,), h, b.input("nw", WIDE, 0.1), normed,
          u32(HIDDEN), u32(0), EPS)
    b.quant(normed, q8, WIDE)
    b.add(HC, "hc_down_silu_dp4a", (LOWRANK // 4,), (32, 4), *b.q4("down", LOWRANK * WIDE // 32), *q8, low,
          u32(LOWRANK), u32(WIDE // 32), f32(0.25))
    b.quant(low, q8, LOWRANK)
    b.add(HC, "hc_up_mix_dp4a", (HIDDEN // 4,), (32, 4), *b.q4("up", WIDE * LOWRANK // 32), *q8, normed, x,
          u32(STREAMS), u32(HIDDEN), u32(LOWRANK // 32))
    if inject:
        b.gemv_f32("inj", normed, STREAMS, WIDE)
        b.inject = b.case.reference[-1]
    b.quant(x, q8, HIDDEN)


def mixer(b):
    mixer_steps(b, b.input("h", WIDE))


def final_mixer(b):
    mixer_steps(b, b.input("h", WIDE), inject=False)


def inject_mixer(b):
    h = b.case.state("h", b.values(WIDE))
    b.add(HC, "hc_inject_streams", (10, STREAMS), (256,), h, b.input("y", HIDDEN), b.input("i", STREAMS),
          u32(STREAMS), u32(HIDDEN))
    mixer_steps(b, h)


def shared(b):
    h = b.case.state("h", b.values(WIDE))
    gu, act, q8 = b.input("gu", 2 * INTER), b.out("act", INTER), b.q8("s", INTER)
    b.add(MOE, "swiglu_vec", (3,), (256,), gu, act, u32(INTER))
    b.quant(act, q8, INTER)
    y = b.case.dead_scratch("y", b.values(HIDDEN))
    b.add(MOE, "add_gated_vec", (10,), (256,), y, b.input("src", HIDDEN), b.input("g", 1), u32(HIDDEN))
    b.add(HC, "hc_inject_streams", (10, STREAMS), (256,), h, y, b.input("prior", STREAMS), u32(STREAMS),
          u32(HIDDEN))
    mixer_steps(b, h)


def linear(b):
    width, value = 10240, 6144
    qkv, conv, out = b.input("qkv", width), b.out("conv", width), b.out("out", value)
    history = b.case.state("history", b.values(width * 3))
    state = b.case.state("state", b.values(48 * 128 * 128, 0.1))
    b.add(LINEAR, "conv1d_silu_step", (width // 256,), (256,), qkv, history, b.input("cw", width * 4, 0.5),
          conv, u32(width), u32(4), u32(1))
    alog = b.case.input("alog", activations(b.rng, 48, scale=0.5))
    b.add(LINEAR, "deltanet_step", (48,), (128,), conv, b.input("a", 48), b.input("b", 48), alog,
          b.input("dt", 48), state, out, u32(16), u32(48), u32(128))
    b.add(LINEAR, "rmsnorm_gated_sigmoid", (48,), (128,), out, b.input("z", value), b.input("gw", 128), out,
          u32(128), EPS)
    b.quant(out, b.q8("o", value), value)


def router(b):
    b.add(MOE, "moe_router_topk", (1,), (256,), b.input("logits", 512, 2.0), b.out("ids", 10),
          b.out("w", 10), u32(512), u32(10))


def attention_at(position, mrope=False, remote=False):
    def build(b):
        b.remote = remote
        tokens, groups, budget = position + 1, position // 4 + 1, 512
        pos = b.case.input("pos", np.array([position], np.uint32))
        table = null_pointer()
        if mrope:
            table = b.case.input("mrope", b.rng.integers(0, 5000, tokens * 3).astype(np.uint32))
        query, tail = b.out("iq", 512), b.case.state("tail", b.values(128))
        keys = b.case.state("keys", activations(b.rng, groups * 128).astype(np.float16))
        scores, top = b.out("scores", groups), b.out("top", budget)
        b.add(ATTN, "qsa_indexer_prep", (1,), (128,), b.input("iqk", 640), b.input("qln", 128, 0.1),
              b.input("kln", 128, 0.1), query, tail, keys, pos, u32(4), u32(128), u32(64), f32(1e7), EPS, table)
        b.add(ATTN, "qsa_score_groups", (256,), (256,), query, keys, scores, pos, u32(4), u32(128), u32(budget))
        b.add(ATTN, "qsa_topk_groups", (1,), (1024,), scores, top, pos, u32(budget))
        kv = (*b.q4("k", tokens * 16), *b.q4("v", tokens * 16))
        partial, stats = b.out("po", 32 * 24 * 256), b.out("pml", 32 * 24 * 2)
        b.add(ATTN, "gqa_q4_sparse_splitk", (4, 32), (32, 8), b.input("q", 6144, 2.0), *kv, top, partial,
              stats, pos, u32(24), u32(2), u32(256), u32(budget), u32(32))
        b.add(ATTN, "gqa_q4_splitk_reduce", (24,), (256,), partial, stats, b.input("gate", 6144),
              b.out("out", 6144), u32(24), u32(256), u32(32))
    return build


def argmax_of(make):
    def build(b):
        values = make(b)
        b.add(HC, "argmax_f32", (1,), (256,), b.case.input("logits", values), b.out("id", 1), u32(len(values)))
    return build


def tied_logits(b):
    values = activations(b.rng, 248320)
    values[b.rng.choice(248320, 40, replace=False)] = 50.0
    return values


CASES = {
    "project": ("project", project), "project_f32": ("project", project_f32), "project_wide": ("project", project_wide),
    "project_narrow": ("project", project_narrow),
    "mixer": ("mixer", mixer), "final_mixer": ("mixer", final_mixer), "inject_mixer": ("mixer", inject_mixer),
    "shared": ("mixer,shared", shared), "linear": ("linear", linear),
    "router": ("router", router),
    "attention_first": ("attention", attention_at(0)), "attention_short": ("attention", attention_at(302)),
    "attention_dense": ("attention", attention_at(2047)),
    "attention_sparse": ("attention", attention_at(9001)),
    "attention_mrope": ("attention", attention_at(6003, mrope=True)),
    "attention_long": ("attention", attention_at(40000)),
    "remote_short": ("attention", attention_at(302, remote=True)),
    "remote_dense": ("attention", attention_at(2046, remote=True)),
    "remote_sparse": ("attention", attention_at(9001, remote=True)),
    "remote_long": ("attention", attention_at(80000, remote=True)),
    "argmax": ("argmax", argmax_of(lambda b: b.values(248320))),
    "argmax_ties": ("argmax", argmax_of(tied_logits)),
    "argmax_flat": ("argmax", argmax_of(lambda b: np.full(5000, -np.inf, np.float32))),
}


def build_case(name, profile, probe, feature_bits, seed=7):
    features, build = CASES[name]
    builder = Builder(name, profile, seed)
    build(builder)
    mask = sum(feature_bits(f) for f in features.split(","))
    builder.case.candidate = probe.route(builder.case.reference, mask, builder.inject, builder.remote)
    return builder.case
