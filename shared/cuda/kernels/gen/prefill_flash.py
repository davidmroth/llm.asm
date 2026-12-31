"""gqa_flash_q4_sparse_tc for the Flash Next shape with prefetched cache rows."""

from attention import DIM, GROUP, HEADS, KV_HEADS, LOWEST, ROW, SCALE_ROW, exp
from ptx import ONE, ZERO, Kernel, broadcast, f32_literal, mem, pointers, shuffle, sigmoid, vec, words

STRIDE = 2 * DIM               # Bytes per staged row of 256 halves.
WARPS = 4
THRESHOLD = "0fF1800000"
MMA = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"


def pack(k, low, high):
    return k.op("b32", "cvt.rn.f16x2.f32", high, low)


def dequantize(k, word, scale):
    """Eight (nibble - 8) * scale values as four f16 pairs.

    The product of a 4-bit integer and an f16 scale is exact in FP32, so one
    f16 multiply rounds exactly like the reference's FP32 path.
    """
    pairs = []
    for i in range(4):
        shifted = k.op("b32", "shr.u32", word, 8 * i) if i else word
        spread = k.op("b32", "mul.lo.u32", k.op("b32", "and.b32", shifted, 0xff), 0x1001)
        biased = k.op("b32", "lop3.b32", spread, "0x000f000f", "0x64006400", "0xEA")
        centered = k.op("b32", "sub.rn.f16x2", biased, k.op("b32", "mov.b32", "0x64086408"))
        pairs.append(k.op("b32", "mul.rn.f16x2", centered, scale))
    return pairs


def chunk(k, row, index):
    """Offset of 16-byte chunk `index` of a staged row, swizzled against bank conflicts."""
    return k.sat(k.u("mul.lo.u32", row, STRIDE), k.u("xor.b32", index, k.u("and.b32", row, 7)), 16)


def offset(k, base, by):
    return k.u("add.u32", base, by)


class Block:
    def __init__(self, k, warps):
        self.k, self.warps = k, warps
        self.loads = -(-16 // warps)   # Cache rows each warp fetches per tile.
        self.lane, self.warp = k.u("mov.u32", "%tid.x"), k.u("mov.u32", "%tid.y")
        self.gid, self.quad = k.u("shr.u32", self.lane, 2), k.u("and.b32", self.lane, 3)
        tile = k.u("mov.u32", "%ctaid.x")
        self.index = k.u("mov.u32", "%ctaid.y")
        self.token = k.u("shl.b32", self.index, 4)
        self.head = k.sat(self.warp, tile, warps)
        self.kv = k.u("div.u32", tile, GROUP // warps)
        self.length = k.u("min.u32", k.u("sub.u32", k.arg["B"], self.token), 16)
        self.pos = k.u("add.u32", k.arg["start"], self.token)
        before = k.u("shr.u32", self.pos, 2)
        sparse = k.both(k.pred("ne.u64", k.arg["top"], 0), k.pred("gt.u32", before, k.arg["budget"]))
        self.top = k.at(k.arg["top"], k.u("mul.lo.u32", self.index, k.arg["budget"]), 4)
        self.sparse = k.u("selp.u32", k.u("shl.b32", k.arg["budget"], 2), 0, sparse)
        self.tail = k.u("selp.u32", k.u("shl.b32", before, 2), 0, sparse)
        self.count = k.u("sub.u32", k.u("add.u32", k.u("add.u32", self.pos, self.length), self.sparse), self.tail)

    def row(self, name, r, column):
        k = self.k
        return k.at(k.at(k.arg[name], k.u("mad.lo.u32", k.u("add.u32", self.token, r), HEADS, self.head), 4 * DIM),
                    column, 4)

    def cache_row(self, j):
        return self.k.u("add.u32", self.warp, self.warps * j)

    def position(self, it):
        """Cache position of iteration `it`, clamped to a readable one."""
        k = self.k
        it = k.u("min.u32", it, k.u("sub.u32", self.count, 1))
        where = k.u("add.u32", self.tail, k.u("sub.u32", it, self.sparse))
        chosen = k.pred("lt.u32", it, self.sparse)
        group = k.op("u32", "ld.global.nc.u32", mem(k.at(self.top, k.u("shr.u32", it, 2), 4)), when=chosen)
        k.into(where, "mad.lo.u32", group, 4, k.u("and.b32", it, 3), when=chosen)
        return where


def load_queries(b):
    k = b.k
    base = k.sat(k.alloc("queries", WARPS * 16 * STRIDE), b.warp, 16 * STRIDE)
    scale = k.f("rsqrt.approx.f32", f32_literal(DIM))
    source, target = b.row("q", 0, k.u("shl.b32", b.lane, 3)), base
    r, loop = k.u("mov.u32", 0), k.label("QUERY")
    k.place(loop)
    valid = k.pred("lt.u32", r, b.length)
    values = [k.f("mov.f32", ZERO) for _ in range(8)]
    for i in (0, 4):
        k.into(vec(values[i:i + 4]), "ld.global.nc.v4.f32", mem(source, 4 * i), when=valid)
    values = [k.f("mul.rn.f32", v, scale) for v in values]
    pairs = [pack(k, values[i], values[i + 1]) for i in range(0, 8, 2)]
    k.store(offset(k, target, chunk(k, r, b.lane)), vec(pairs), space="shared", kind="v4.b32")
    k.into(source, "add.u64", source, HEADS * DIM * 4)
    k.into(r, "add.u32", r, 1)
    k.jump(loop, k.pred("lt.u32", r, 16))
    k.emit("bar.warp.sync 0xffffffff")
    return Reader(k, base, a_reader(b))


class ParkedQueries:
    """Query fragments kept in the output rows until the results replace them.

    Twelve heads of queries exceed shared memory. The first eight output rows
    of a head hold exactly its 16 fragments, in the order each lane reads them.
    """

    def __init__(self, b):
        self.k = k = b.k
        rows = [k.u("add.u32", b.gid, 8 * h) for h in range(2)]
        valid = [k.pred("lt.u32", r, b.length) for r in rows]
        sources = [b.row("q", r, k.u("shl.b32", b.quad, 1)) for r in rows]
        self.valid = valid[0]
        self.base = b.row("out", b.gid, k.u("shl.b32", b.quad, 2))
        scale = k.f("rsqrt.approx.f32", f32_literal(DIM))
        for step in range(DIM // 16):
            fragment = []
            for column, h in ((0, 0), (0, 1), (32, 0), (32, 1)):
                pair = [k.f("mov.f32", ZERO) for _ in range(2)]
                k.into(vec(pair), "ld.global.nc.v2.f32", mem(sources[h], 64 * step + column), when=valid[h])
                fragment.append(pack(k, *(k.f("mul.rn.f32", v, scale) for v in pair)))
            k.store(self.base, vec(fragment), 64 * step, kind="v4.b32", when=self.valid)

    def load(self, step):
        regs = [self.k.op("b32", "mov.b32", 0) for _ in range(4)]
        self.k.into(vec(regs), "ld.global.v4.b32", mem(self.base, 64 * step), when=self.valid)
        return regs


class Cache:
    """Raw cache rows for one 16-position tile, dealt round-robin to the warps."""

    def __init__(self, b):
        self.b, k = b, b.k
        self.rows = [[k.reg("b32") for _ in range(4)] for _ in range(b.loads)]
        self.data = k.sat(k.u("mul.lo.u32", b.kv, DIM // 2), b.lane, 4)
        self.scale = k.sat(k.u("mul.lo.u32", b.kv, DIM // 16), k.u("and.b32", b.lane, 7), 2)

    def fetch(self, it):
        k, b = self.b.k, self.b
        for j, (kq, vq, ks, vs) in enumerate(self.rows):
            where = b.position(k.u("add.u32", it, b.cache_row(j)))
            data = k.d("cvt.u64.u32", self.data)
            data = k.d("mad.wide.u32", where, ROW, data)
            scale = k.d("mad.wide.u32", where, SCALE_ROW, k.d("cvt.u64.u32", self.scale))
            for reg, name in ((kq, "kq"), (vq, "vq")):
                k.into(reg, "ld.global.nc.u32", mem(k.d("add.u64", k.arg[name], data)))
            for reg, name in ((ks, "ks"), (vs, "vs")):
                half = k.op("b16", "ld.global.nc.b16", mem(k.d("add.u64", k.arg[name], scale)))
                k.into(reg, "mov.b32", vec([half, half]))

    def snapshot(self):
        return [[self.b.k.op("b32", "mov.b32", r) for r in row] for row in self.rows]


def stage(b, rows, it, keys, values):
    k = b.k
    done = k.label("STAGED")
    owner = k.u("shr.u32", b.lane, 2)
    for j, (kq, vq, ks, vs) in enumerate(rows):
        row = b.cache_row(j)
        if b.warps * (j + 1) > 16:
            k.jump(done, k.pred("ge.u32", row, 16))
        valid = k.pred("lt.u32", k.u("add.u32", it, row), b.count)
        slot = chunk(k, row, b.lane)
        for target, word, scale in ((keys, kq, ks), (values, vq, vs)):
            pairs = [k.op("b32", "selp.b32", p, 0, valid)
                     for p in dequantize(k, word, broadcast(k, scale, owner, "b32"))]
            k.store(offset(k, target, slot), vec(pairs), 0, "shared", "v4.b32")
    k.place(done)


def a_reader(b):
    """ldmatrix.x4 offset for an A fragment."""
    return chunk(b.k, b.k.u("and.b32", b.lane, 15), b.k.u("shr.u32", b.lane, 4))


def b_reader(b):
    """ldmatrix.x4 offset for two B fragments."""
    k = b.k
    row = k.sat(k.u("and.b32", b.lane, 7), k.u("shr.u32", b.lane, 4), 8)
    return chunk(k, row, k.u("and.b32", k.u("shr.u32", b.lane, 3), 1))


class Reader:
    """The four swizzled ldmatrix addresses that cover any 16-column step."""

    def __init__(self, k, base, start, transpose=False):
        self.k, self.transpose = k, transpose
        self.phases = [offset(k, base, k.u("xor.b32", start, 32 * i)) for i in range(4)]

    def load(self, step):
        regs = self.k.regs("b32", 4)
        self.k.into(vec(regs), f"ldmatrix.sync.aligned.m8n8.x4{'.trans' if self.transpose else ''}.shared.b16",
                    mem(self.phases[step % 4], 128 * (step // 4)))
        return regs


def mma(k, acc, a, b):
    k.into(vec(acc), MMA, vec(a), vec(b), vec(acc))


def zeros(k):
    return [k.f("mov.f32", ZERO) for _ in range(4)]


def quad_reduce(k, value, opcode):
    for mask in (1, 2):
        value = k.f(opcode, value, shuffle(k, value, mask))
    return value


def guarded_exp(k, value, peak, valid):
    return k.f("selp.f32", exp(k, k.f("sub.f32", value, peak)), ZERO, valid)


def softmax(b, scores, it, h, peak, total):
    """One online-softmax step. Returns (alpha, low pair, high pair)."""
    k = b.k
    limit = k.u("add.u32", b.pos, k.u("add.u32", b.gid, 8 * h))
    valid = []
    for i, offset in enumerate((0, 1, 8, 9)):
        col = k.sat(k.u("add.u32", it, offset), b.quad, 2)
        causal = k.pred("le.u32", k.u("add.u32", b.tail, k.u("sub.u32", col, b.sparse)), limit)
        allowed = k.op("pred", "or.pred", k.pred("lt.u32", col, b.sparse), causal)
        valid.append(k.both(k.pred("lt.u32", col, b.count), allowed))
        k.into(scores[i], "mov.f32", LOWEST, when="!" + valid[i])
    best = quad_reduce(k, k.f("max.f32", k.f("max.f32", scores[0], scores[1]),
                              k.f("max.f32", scores[2], scores[3])), "max.f32")
    new = k.f("max.f32", peak, best)
    alpha = guarded_exp(k, peak, new, k.pred("gt.f32", peak, THRESHOLD))
    live = k.pred("gt.f32", new, THRESHOLD)
    p = [guarded_exp(k, s, new, k.both(v, live)) for s, v in zip(scores, valid)]
    part = quad_reduce(k, k.f("add.f32", k.f("add.f32", p[0], p[1]), k.f("add.f32", p[2], p[3])), "add.f32")
    k.into(total, "fma.rn.f32", total, alpha, part)
    k.into(peak, "mov.f32", new)
    return alpha, pack(k, p[0], p[1]), pack(k, p[2], p[3])


def store_output(b, out, totals):
    k = b.k
    for h in range(2):
        r = k.u("add.u32", b.gid, 8 * h)
        skip = k.label("SKIP")
        k.jump(skip, k.pred("ge.u32", r, b.length))
        inverse = k.f("div.rn.f32", ONE, totals[h])
        column = k.u("shl.b32", b.quad, 1)
        gate, target = b.row("gate", r, column), b.row("out", r, column)
        for n, acc in enumerate(out):
            gates = k.load_vec(gate, 2, 32 * n, "global.nc")
            values = [k.f("mul.rn.f32", k.f("mul.rn.f32", acc[2 * h + c], inverse), sigmoid(k, gates[c]))
                      for c in range(2)]
            k.store(target, vec(values), 32 * n, kind="v2.f32")
        k.place(skip)


def attend(b, queries, key_in, value_in, it, peaks, totals, out):
    """Fold one staged tile into the running softmax and output."""
    k = b.k
    scores = [zeros(k), zeros(k)]
    for s in range(DIM // 16):
        a, kb = queries.load(s), key_in.load(s)
        mma(k, scores[0], a, kb[:2])
        mma(k, scores[1], a, kb[2:])
    steps = [softmax(b, scores[0][2 * h:2 * h + 2] + scores[1][2 * h:2 * h + 2], it, h, peaks[h], totals[h])
             for h in range(2)]
    p = [steps[0][1], steps[1][1], steps[0][2], steps[1][2]]
    for n in range(0, DIM // 8, 2):
        vb = value_in.load(n // 2)
        for i in range(2):
            acc = out[n + i]
            for c in range(4):
                k.into(acc[c], "mul.rn.f32", acc[c], steps[c // 2][0])
            mma(k, acc, p, vb[2 * i:2 * i + 2])


def flash(name, warps, shared):
    """`shared` gives every head of a KV group one CTA, so the cache is read once."""
    k = Kernel(name, "gqa_flash_q4_sparse_tc for 24 heads, 2 KV heads and 256 dims.\n"
               f"gridDim=({HEADS // warps}, ceil(B/16)), blockDim=(32,{warps}).",
               pointers("q", "gate", "kq", "ks", "vq", "vs", "top", "out") +
               words("start", "B", "nh", "nkvh", "hd", "budget"))
    if shared:
        k.limits = f".maxntid 32, {warps}, 1"
    b = Block(k, warps)
    queries = ParkedQueries(b) if shared else load_queries(b)
    keys, values = k.alloc("keys", 16 * STRIDE), k.alloc("values", 16 * STRIDE)
    key_in, value_in = Reader(k, keys, b_reader(b)), Reader(k, values, a_reader(b), True)
    peaks = [k.f("mov.f32", LOWEST) for _ in range(2)]
    totals = [k.f("mov.f32", ZERO) for _ in range(2)]
    out = [zeros(k) for _ in range(DIM // 8)]
    cache = Cache(b)
    it, loop = k.u("mov.u32", 0), k.label("TILE")
    # The shared form has no registers to spare for the next tile.
    if not shared:
        cache.fetch(it)
    k.place(loop)
    if shared:
        cache.fetch(it)
        rows = cache.rows
    else:
        rows = cache.snapshot()
        cache.fetch(k.u("add.u32", it, 16))
    k.barrier()
    stage(b, rows, it, keys, values)
    k.barrier()
    attend(b, queries, key_in, value_in, it, peaks, totals, out)
    k.into(it, "add.u32", it, 16)
    k.jump(loop, k.pred("lt.u32", it, b.count))
    store_output(b, out, totals)
    k.leave()
    return k


def kernels():
    return [flash("pf_flash", WARPS, False), flash("pf_flash_shared", GROUP, True)]
