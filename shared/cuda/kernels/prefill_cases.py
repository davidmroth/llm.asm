"""Reference launch sequences, as engine_prefill.inc issues them, for each prefill step."""

from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np

from cuda_harness import f32, null_pointer, u32
from decode_cases import ATTN, EPS, HC, HIDDEN, INTER, LINEAR, LOWRANK, MOE, STREAMS, WIDE, Builder
from exact_compare import activations, q4_weights
from expert_routes import canonical_grouping, choose_experts, group_routes

TC = ("gemm_q4_0_tc.ptx",)
WARPS = (32, 4)
EXPERTS, TOPK = 512, 10
SAMPLE_EXPERTS = 64
KEY_HEADS, VALUE_HEADS, LINEAR_DIM = 16, 48, 128
HEADS, KV_HEADS, HEAD_DIM, BUDGET = 24, 2, 256, 512
ROPE = (u32(64), f32(1e7), EPS)
FULL = 8192
SOURCE_VALUES = 1 << 21


def ceil_div(a, b):
    return -(-a // b)


def pitch(rows):
    return ceil_div(rows, 32) * 32


def bulk_values(rng, count, profile="normal", scale=1.0):
    """Like `activations`, but large inputs repeat a sample with a distinct gain per repeat."""
    if count <= SOURCE_VALUES:
        return activations(rng, count, profile, scale)
    source = activations(rng, SOURCE_VALUES - 37, profile, scale)
    repeats = ceil_div(count, len(source))
    gains = rng.uniform(0.5, 1.5, (repeats, 1)).astype(np.float32)
    return (source[None, :] * gains).ravel()[:count]


@lru_cache(maxsize=8)
def bulk_q4(blocks):
    nibbles, scales = q4_weights(np.random.default_rng(blocks), min(blocks, 1 << 18))
    repeats = ceil_div(blocks, len(scales))
    return nibbles.tobytes() * repeats, scales.tobytes() * repeats


@lru_cache(maxsize=8)
def bulk_f32(count):
    return bulk_values(np.random.default_rng(count), count, scale=0.05).tobytes()


class PrefillBuilder(Builder):
    def __init__(self, name, profile, tokens, seed=7):
        super().__init__(f"{name}[{tokens}]", profile, seed)
        self.tokens = tokens

    def values(self, count, scale=1.0):
        return bulk_values(self.rng, count, self.profile, scale)

    def calm(self, count, scale=1.0):
        """Ordinary values for inputs whose range the engine bounds upstream."""
        return bulk_values(self.rng, count, "normal", scale)

    def rows(self, name, width, scale=1.0):
        return self.input(name, self.tokens * width, scale)

    def rows_out(self, name, width):
        return self.out(name, self.tokens * width)

    def q4(self, name, blocks):
        nibbles, scales = bulk_q4(blocks)
        return self.raw(name + ".q", nibbles[:blocks * 16]), self.raw(name + ".s", scales[:blocks * 2])

    def q8_rows(self, name, rows, width):
        return self.q8(name, pitch(rows) * width)

    def quantize(self, x, q8, rows, width, inv_hc=0.0):
        grid_y = min(rows, 65535)
        self.add(TC, "quantize_q8_0_blockmajor", (ceil_div(width // 32, 4), grid_y, ceil_div(rows, grid_y)),
                 WARPS, x, *q8, u32(rows), u32(width // 32), f32(inv_hc))

    def quantized(self, name, x, width, inv_hc=0.0):
        q8 = self.q8_rows(name, self.tokens, width)
        self.quantize(x, q8, self.tokens, width, inv_hc)
        return q8

    def gemm(self, name, q8, rows, columns):
        y = self.rows_out(name, rows)
        self.add(TC, "gemm_q4_0_tc", (ceil_div(rows, 64), ceil_div(self.tokens, 32)), WARPS,
                 *self.q4(name, rows * columns // 32), *q8, y, u32(rows), u32(self.tokens), u32(columns // 32))
        return y

    def gemm_f32(self, name, x, rows, columns):
        y = self.rows_out(name, rows)
        grid_y = self.tokens if rows <= 4 else ceil_div(self.tokens, 8)
        self.add(HC, "gemm_f32_batched", (ceil_div(rows, 4), grid_y), WARPS,
                 self.raw(name + ".w", bulk_f32(rows * columns)), x, y, u32(rows), u32(self.tokens),
                 u32(columns), null_pointer(), null_pointer())
        return y

    def norm(self, x, out, groups, width, shared, q8=(null_pointer(), null_pointer())):
        weights = self.input("norm.w", width if shared else groups * width, 0.1)
        self.add(HC, "rmsnorm_zero_centered_batched", (groups, self.tokens), (256,), x, weights, out,
                 u32(self.tokens), u32(groups), u32(width), u32(shared), EPS, *q8)

    def add_inject(self, h, y, shared=null_pointer()):
        self.add(HC, "hc_inject_streams_batched", (ceil_div(HIDDEN, 256), self.tokens), (256,), h, y,
                 self.rows("inject", STREAMS), u32(self.tokens), u32(STREAMS), u32(HIDDEN), shared,
                 self.rows("gate", 1))


def project(b, rows, columns):
    b.gemm("y", b.quantized("x", b.rows("x", columns), columns), rows, columns)


def scores(b, rows, columns):
    b.gemm_f32("y", b.rows("x", columns), rows, columns)


def mixer(b):
    normed, q8 = b.rows_out("hnorm", WIDE), b.q8_rows("m", b.tokens, WIDE)
    b.norm(b.rows("h", WIDE), normed, STREAMS, HIDDEN, 0, q8)
    low = b.gemm("low", q8, LOWRANK, WIDE)
    b.quantize(low, q8, b.tokens, LOWRANK, 1 / STREAMS)
    up = b.gemm("up", q8, WIDE, LOWRANK)
    b.add(HC, "hc_mix_streams_batched", (ceil_div(HIDDEN, 256), b.tokens), (256,), normed, up,
          b.rows_out("x", HIDDEN), u32(b.tokens), u32(STREAMS), u32(HIDDEN))
    b.gemm_f32("inj", normed, STREAMS, WIDE)


def inject(b):
    b.add_inject(b.case.state("h", b.values(b.tokens * WIDE)), b.rows("y", HIDDEN))


def shared(b):
    q8 = b.quantized("x", b.rows("x", HIDDEN), HIDDEN)
    gu, act = b.gemm("gu", q8, 2 * INTER, HIDDEN), b.rows_out("act", INTER)
    b.add(MOE, "swiglu_vec_batched", (ceil_div(INTER, 256), b.tokens), (256,), gu, act, u32(b.tokens),
          u32(INTER))
    out = b.gemm("out", b.quantized("a", act, INTER), HIDDEN, INTER)
    b.add_inject(b.case.state("h", b.values(b.tokens * WIDE)), b.rows("y", HIDDEN), out)


def router(b):
    b.add(MOE, "moe_router_topk_batched", (b.tokens,), (256,), b.rows("logits", EXPERTS, 2.0),
          b.rows_out("ids", TOPK), b.rows_out("w", TOPK), u32(EXPERTS), u32(TOPK))


def route_weights(b):
    return b.rng.uniform(0.01, 0.3, b.tokens * TOPK).astype(np.float32)


def bucket(b, load):
    ids = choose_experts(b.rng, b.tokens, TOPK, EXPERTS, load)
    b.case.canonical = partial(canonical_grouping, topk=TOPK)
    capacity = EXPERTS + len(ids) // 32
    b.add(TC, "moe_bucket_tokens", (1,), (256,), b.case.input("ids", ids),
          b.case.input("w", route_weights(b)), b.case.output("tasks", (capacity + 1) * 16),
          b.out("tokens", len(ids)), b.out("weights", len(ids)), u32(b.tokens), u32(TOPK), u32(EXPERTS),
          b.out("origin", len(ids)))


def experts(b, load):
    ids = choose_experts(b.rng, b.tokens, TOPK, SAMPLE_EXPERTS, load)
    routes, total = group_routes(ids, route_weights(b), TOPK, SAMPLE_EXPERTS), len(ids)
    tasks, origin = b.case.input("tasks", routes.tasks), b.case.input("origin", routes.origin)
    q8 = b.quantized("x", b.rows("x", HIDDEN), HIDDEN)
    act, scattered = b.out("act", total * INTER), b.out("scattered", total * HIDDEN)
    sorted_q8 = b.q8_rows("s", total, INTER)
    blocks = SAMPLE_EXPERTS * INTER * HIDDEN // 32
    b.add(TC, "moe_gate_up_grouped_tc", (ceil_div(INTER, 64), routes.tile_count), WARPS,
          *b.q4("gu", 2 * blocks), *q8, tasks, b.case.input("tokens", routes.tokens), act, u32(INTER),
          u32(HIDDEN // 32), u32(b.tokens))
    b.add(TC, "quantize_q8_0_wave", (ceil_div(INTER // 32, 4), routes.tile_count), WARPS, act, *sorted_q8,
          tasks, u32(total), u32(INTER // 32))
    b.add(TC, "moe_down_grouped_tc", (ceil_div(HIDDEN, 64), routes.tile_count), WARPS, *b.q4("dn", blocks),
          *sorted_q8, tasks, origin, b.case.input("weights", routes.weights), scattered, u32(HIDDEN),
          u32(INTER // 32), u32(total))
    b.add(TC, "sum_experts", (ceil_div(HIDDEN, 256), b.tokens), (256,), scattered,
          b.rows_out("y", HIDDEN), u32(HIDDEN), u32(TOPK))


def dilated_conv(b):
    b.add(LINEAR, "conv1d_silu_batched", (ceil_div(WIDE, 256),), (256,), b.rows("x", WIDE),
          b.case.state("history", b.values(WIDE * 9)), b.input("cw", WIDE * 4, 0.5), b.rows_out("y", WIDE),
          u32(b.tokens), u32(WIDE), u32(4), u32(3))


def deltanet(b, conv, state, out):
    gates = (b.rows("a", VALUE_HEADS), b.rows("b", VALUE_HEADS),
             b.case.input("alog", b.calm(VALUE_HEADS, 0.5)), b.case.input("dt", b.calm(VALUE_HEADS)))
    if b.tokens < 32:
        b.add(LINEAR, "deltanet_prefill_chunk", (VALUE_HEADS, 4), WARPS, conv, *gates, state, out,
              u32(b.tokens), u32(KEY_HEADS), u32(VALUE_HEADS), u32(LINEAR_DIM))
        return
    chunks = ceil_div(b.tokens, 32)
    work = [b.case.output(n, VALUE_HEADS * b.tokens * LINEAR_DIM * 2) for n in ("W", "U", "Qd", "Kd")]
    work += [b.case.output("M", VALUE_HEADS * chunks * 2048), b.out("gexp", VALUE_HEADS * chunks)]
    b.add(LINEAR, "deltanet_wy_prep", (VALUE_HEADS, chunks), WARPS, conv, *gates, *work, u32(b.tokens),
          u32(KEY_HEADS), u32(VALUE_HEADS), u32(LINEAR_DIM))
    b.add(LINEAR, "deltanet_wy_recur_tc", (VALUE_HEADS, 4), WARPS, *work, state, out, u32(b.tokens),
          u32(VALUE_HEADS), u32(LINEAR_DIM))


def linear(b):
    value = VALUE_HEADS * LINEAR_DIM
    width = value + 2 * KEY_HEADS * LINEAR_DIM
    conv, out = b.rows_out("conv", width), b.rows_out("out", value)
    b.add(LINEAR, "conv1d_silu_batched", (ceil_div(width, 256),), (256,), b.rows("qkv", width),
          b.case.state("history", b.values(width * 3)), b.input("cw", width * 4, 0.5), conv, u32(b.tokens),
          u32(width), u32(4), u32(1))
    deltanet(b, conv, b.case.state("state", b.calm(value * LINEAR_DIM, 0.1)), out)
    b.add(LINEAR, "rmsnorm_gated_sigmoid_batched", (VALUE_HEADS, b.tokens), (128,), out, b.rows("z", value),
          b.input("gw", LINEAR_DIM), out, u32(b.tokens), u32(VALUE_HEADS), u32(LINEAR_DIM), EPS,
          *b.q8_rows("o", b.tokens, value))


def select_groups(b, start, groups):
    qk, blocks = b.rows("iqk", 640), ceil_div(b.tokens, 16)
    keys = b.case.state("keys", b.calm(groups * 128).astype(np.float16))
    top = b.out("top", blocks * BUDGET)
    shape = (u32(start), u32(b.tokens), u32(4), u32(128))
    b.add(ATTN, "qsa_indexer_prep_k_only", (1,), (128,), qk, b.input("kln", 128, 0.1),
          b.case.state("tail", b.calm(128)), keys, *shape, *ROPE, null_pointer())
    last = (start + ((b.tokens - 1) & ~15)) >> 2
    if last <= BUDGET:
        return top
    query, group_scores = b.case.output("iq", b.tokens * 1024), b.out("scores", blocks * groups)
    b.add(ATTN, "qsa_indexer_prep_q_f16", (4, b.tokens), (128,), qk, b.input("qln", 128, 0.1), query,
          *shape, *ROPE, null_pointer())
    b.add(ATTN, "qsa_score_blocks_tc", (ceil_div(last, 32), blocks), WARPS, query, keys, group_scores,
          *shape, u32(BUDGET), u32(groups))
    b.add(ATTN, "qsa_topk_blocks", (blocks,), (256,), group_scores, top, u32(start), u32(blocks),
          u32(BUDGET), u32(groups))
    return top


def attention(b, start, remote=False):
    b.remote = remote
    width, kv_width = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    capacity = pitch(start + b.tokens)
    top = select_groups(b, start, capacity // 4)
    size = capacity * kv_width // 32
    nibbles, scales = bulk_q4(size)
    kv = [b.raw(f"kv{i}", data[:size * unit]) for i, (data, unit) in
          enumerate(((nibbles, 16), (scales, 2), (nibbles, 16), (scales, 2)))]
    b.case.outputs += [ref.name for ref in kv]
    key = b.case.state("k", b.values(b.tokens * kv_width))
    b.norm(key, key, KV_HEADS, HEAD_DIM, 1)
    query, gate = b.rows_out("q", width), b.rows_out("gate", width)
    shape = (u32(start), u32(b.tokens), u32(HEADS), u32(KV_HEADS), u32(HEAD_DIM))
    b.add(ATTN, "rope_qnorm_kv_write_q4_batched", (HEADS, b.tokens), (256,), b.rows("qg", 2 * width),
          b.input("qn", HEAD_DIM, 0.1), key, b.rows("v", kv_width), *kv, query, gate, *shape, *ROPE,
          null_pointer())
    b.add(ATTN, "gqa_flash_q4_sparse_tc", (HEADS // 4, ceil_div(b.tokens, 16)), WARPS, query, gate, *kv,
          top, b.rows_out("out", width), *shape, u32(BUDGET))


@dataclass(frozen=True)
class PrefillCase:
    build: object
    # Odd and boundary lengths that run every input profile.
    lengths: tuple = (1, 7, 33, 257)
    # The full-size length, which runs the ordinary profile and is timed.
    full: int = FULL


# Expert outputs grow tenfold, so these cases use a smaller pool and length.
EXPERT_LENGTHS = ((1, 7, 100), 1024)

CASES = {
    "project_qkv": PrefillCase(partial(project, rows=10240, columns=HIDDEN)),
    "project_kv": PrefillCase(partial(project, rows=512, columns=HIDDEN)),
    "project_out": PrefillCase(partial(project, rows=HIDDEN, columns=6144)),
    "scores_router": PrefillCase(partial(scores, rows=EXPERTS, columns=HIDDEN)),
    "scores_gates": PrefillCase(partial(scores, rows=VALUE_HEADS, columns=HIDDEN)),
    "scores_inject": PrefillCase(partial(scores, rows=STREAMS, columns=WIDE)),
    "scores_single": PrefillCase(partial(scores, rows=1, columns=HIDDEN)),
    "mixer": PrefillCase(mixer),
    "inject": PrefillCase(inject),
    "shared": PrefillCase(shared),
    "router": PrefillCase(router),
    **{f"bucket_{load}": PrefillCase(partial(bucket, load=load)) for load in ("even", "uneven", "crowded")},
    **{f"experts_{load}": PrefillCase(partial(experts, load=load), *EXPERT_LENGTHS)
       for load in ("even", "uneven", "crowded")},
    "conv_dilated": PrefillCase(dilated_conv, (7, 9, 70, 257)),
    "linear": PrefillCase(linear, (1, 7, 32, 257)),
    "attention_first": PrefillCase(partial(attention, start=0)),
    "attention_crossing": PrefillCase(partial(attention, start=2001)),
    "attention_long": PrefillCase(partial(attention, start=60003)),
    "attention_remote_first": PrefillCase(partial(attention, start=0, remote=True), (1, 7, 12, 33)),
    "attention_remote_crossing": PrefillCase(partial(attention, start=2001, remote=True)),
    "attention_remote_long": PrefillCase(partial(attention, start=60003, remote=True), (7, 12, 33)),
}


def build_case(name, profile, tokens, probe, features, seed=7):
    builder = PrefillBuilder(name, profile, tokens, seed)
    CASES[name].build(builder)
    builder.case.candidate = probe.route_prefill(builder.case.reference, features, builder.remote)
    return builder.case
