"""Shared tensor-core main loop for the Q4_0 x Q8_0 prefill kernels."""

from dataclasses import dataclass

from ptx import ZERO, mem, silu, vec

# 1.5 * 2**23 as FP32 bits. Adding a small integer to it and subtracting the
# same value in FP32 converts exactly, on the full-rate FP32 pipe.
MAGIC_BITS, MAGIC = "0x4B400000", "0f4B400000"
NIBBLES = "0x0f0f0f0f"


@dataclass(frozen=True)
class Shape:
    """Tiling of one CTA. Each warp owns `mt` 16-row tiles x `nt` 8-token tiles."""
    wm: int = 4
    wn: int = 1
    mt: int = 1
    nt: int = 4
    depth: int = 4      # Q4 blocks per pipeline stage.
    stages: int = 3

    @property
    def warps(self):
        return self.wm * self.wn

    @property
    def rows(self):
        return 16 * self.mt * self.wm

    @property
    def tokens(self):
        return 8 * self.nt * self.wn


class Warp:
    def __init__(self, k, shape):
        self.k, self.shape = k, shape
        self.lane = k.u("mov.u32", "%tid.x")
        self.index = k.u("mov.u32", "%tid.y")
        self.thread = k.sat(self.lane, self.index, 32)
        self.gid = k.u("shr.u32", self.lane, 2)
        self.quad = k.u("and.b32", self.lane, 3)
        self.m = k.u("and.b32", self.index, shape.wm - 1)
        self.n = k.u("shr.u32", self.index, shape.wm.bit_length() - 1)


@dataclass(frozen=True)
class Copy:
    """One asynchronous copy repeated for every stage."""
    target: str
    source: str
    size: int
    step: object
    skip: str = None
    when: str = None

    def issue(self, k, offset):
        guard = f"@{self.when} " if self.when else ""
        cache = "cg" if self.size == 16 else "ca"
        extra = f", {self.skip}" if self.skip else ""
        k.emit(f"{guard}cp.async.{cache}.shared.global {mem(self.target, offset)}, [{self.source}], "
               f"{self.size}{extra}")
        k.into(self.source, "add.u64", self.source, self.step)


def split(k, value, width):
    """(value // width, value % width)."""
    if width & (width - 1):
        return k.u("div.u32", value, width), k.u("rem.u32", value, width)
    return k.u("shr.u32", value, width.bit_length() - 1), k.u("and.b32", value, width - 1)


def inside(k, index, first, limit, threads):
    return k.pred("lt.u32", index, limit) if first + threads > limit else None


def unpack(k, low, high):
    a = []
    for word in (low, high):
        a.append(k.op("b32", "and.b32", word, NIBBLES))
        a.append(k.op("b32", "and.b32", k.op("b32", "shr.u32", word, 4), NIBBLES))
    return [a[0], a[2], a[1], a[3]]


def accumulate(k, accs, a, b, meta, scales):
    """acc += (dot * sx + bias) * sw for one m16n8k32 tile."""
    start = k.op("b32", "mov.b32", MAGIC_BITS)
    dots = k.regs("b32", 4)
    k.into(vec(dots), "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32", vec(a), vec(b), vec([start] * 4))
    for i, (acc, dot) in enumerate(zip(accs, dots)):
        value = k.f("sub.rn.f32", dot, MAGIC)
        value = k.f("fma.rn.f32", value, meta[2 * (i % 2)], meta[2 * (i % 2) + 1])
        k.into(acc, "fma.rn.f32", value, scales[i // 2], acc)


def matrix_row(k, base, row, blocks, size):
    return k.d("mad.lo.u64", k.d("mul.wide.u32", row, blocks), size, base)


class Weights:
    """Stages `shape.rows` weight rows. `row_of(i)` maps a tile row to a matrix row."""

    def __init__(self, warp, row_of, blocks):
        self.k, self.warp, self.shape = warp.k, warp, warp.shape
        k, s = self.k, self.shape
        self.stride = 16 * s.depth
        self.scale_at = s.rows * self.stride
        self.size = self.scale_at + s.rows * 2 * s.depth
        self.base = k.alloc("weights", self.size * s.stages)
        self.copies = []
        chunks = s.rows * s.depth
        for first in range(0, chunks, 32 * s.warps):
            chunk = k.u("add.u32", warp.thread, first)
            row = k.u("shr.u32", chunk, s.depth.bit_length() - 1)
            block = k.u("and.b32", chunk, s.depth - 1)
            source = k.at(matrix_row(k, k.arg["wq"], row_of(row), blocks, 16), block, 16)
            target = k.u("add.u32", self.base, k.u("add.u32", k.u("mul.lo.u32", row, self.stride),
                                                    self.swizzle(row, block)))
            self.copies.append(Copy(target, source, 16, 16 * s.depth))
        for first in range(0, s.rows, 32 * s.warps):
            row = k.u("add.u32", warp.thread, first)
            source = matrix_row(k, k.arg["ws"], row_of(row), blocks, 2)
            target = k.sat(k.u("add.u32", self.base, self.scale_at), row, 2 * s.depth)
            self.copies.append(Copy(target, source, 2 * s.depth, 2 * s.depth,
                                    when=inside(k, row, first, s.rows, 32 * s.warps)))
        row = k.sat(warp.gid, warp.m, 16 * s.mt)
        line = k.sat(self.base, row, self.stride)
        self.readers = [k.sat(k.u("add.u32", line, self.swizzle(row, b)), warp.quad, 4)
                        for b in range(s.depth)]
        self.scale_reader = k.sat(k.u("add.u32", self.base, self.scale_at), row, 2 * s.depth)

    def swizzle(self, row, block):
        k, depth = self.k, self.shape.depth
        mixed = k.u("and.b32", k.u("xor.b32", k.u("shr.u32", row, 1 if depth == 4 else 0), block), depth - 1)
        return k.u("shl.b32", mixed, 4)

    def fetch(self, stage):
        for copy in self.copies:
            copy.issue(self.k, stage * self.size)

    def scales(self, stage, tile):
        k, width = self.k, 2 * self.shape.depth
        return [[k.f("cvt.f32.f16", half) for half in
                 k.load_vec(self.scale_reader, self.shape.depth, stage * self.size + (16 * tile + 8 * h) * width,
                            "shared", "b16")] for h in range(2)]

    def fragment(self, stage, tile, block):
        k, at = self.k, stage * self.size + 16 * tile * self.stride
        reader = self.readers[block]
        return unpack(k, k.load(reader, at, "shared", "u32"), k.load(reader, at + 8 * self.stride, "shared", "u32"))


class Inputs:
    """Stages `shape.tokens` Q8 rows. `source_of(i)` returns (row, skip predicate)."""

    def __init__(self, warp, source_of, pitch):
        self.k, self.shape = warp.k, warp.shape
        k, s = self.k, self.shape
        self.meta_at = 32 * s.tokens
        self.block_size = 40 * s.tokens
        self.size = self.block_size * s.depth
        self.base = k.alloc("inputs", self.size * s.stages)
        self.copies = []
        threads = 32 * s.warps
        x_step, m_step = k.d("mul.wide.u32", pitch, 32 * s.depth), k.d("mul.wide.u32", pitch, 8 * s.depth)
        for first in range(0, 2 * s.tokens * s.depth, threads):
            chunk = k.u("add.u32", warp.thread, first)
            slot = k.u("shr.u32", chunk, 1)
            half = k.u("and.b32", chunk, 1)
            row, skip, block, token = self.locate(slot, source_of, pitch)
            source = k.at(k.at(k.arg["xq"], row, 32), half, 16)
            target = k.sat(k.sat(k.sat(self.base, block, self.block_size), token, 32), half, 16)
            self.copies.append(Copy(target, source, 16, x_step, skip,
                                    inside(k, chunk, first, 2 * s.tokens * s.depth, threads)))
        for first in range(0, s.tokens * s.depth, threads):
            slot = k.u("add.u32", warp.thread, first)
            row, skip, block, token = self.locate(slot, source_of, pitch)
            target = k.sat(k.sat(k.u("add.u32", self.base, self.meta_at), block, self.block_size), token, 8)
            self.copies.append(Copy(target, k.at(k.arg["xm"], row, 8), 8, m_step, skip,
                                    inside(k, slot, first, s.tokens * s.depth, threads)))
        token = k.u("mul.lo.u32", warp.n, 8 * s.nt)
        self.reader = k.sat(k.sat(self.base, k.u("add.u32", token, warp.gid), 32), warp.quad, 8)
        self.meta_reader = k.sat(k.sat(k.u("add.u32", self.base, self.meta_at), token, 8), warp.quad, 16)

    def locate(self, slot, source_of, pitch):
        k = self.k
        block, token = split(k, slot, self.shape.tokens)
        row, skip = source_of(token)
        return k.u("mad.lo.u32", block, pitch, row), skip, block, token

    def fetch(self, stage):
        for copy in self.copies:
            copy.issue(self.k, stage * self.size)

    def fragment(self, stage, tile, block):
        at = stage * self.size + block * self.block_size
        return (self.k.load_vec(self.reader, 2, at + 256 * tile, "shared", "u32", "b32"),
                self.k.load_vec(self.meta_reader, 4, at + 64 * tile, "shared"))


def compute_stage(k, shape, weights, inputs, accs, stage, active):
    scales = [weights.scales(stage, m) for m in range(shape.mt)]
    for block in range(shape.depth):
        a = [weights.fragment(stage, m, block) for m in range(shape.mt)]
        done = k.label("BLOCK")
        for n in range(shape.nt):
            if active and n:
                k.jump(done, f"!{active[n]}")
            b, meta = inputs.fragment(stage, n, block)
            for m in range(shape.mt):
                accumulate(k, accs[m][n], a[m], b, meta, (scales[m][0][block], scales[m][1][block]))
        k.place(done)


def main_loop(k, shape, weights, inputs, blocks, active=None):
    """Run every stage. Requires `blocks` to be a positive multiple of `depth`."""
    accs = [[[k.f("mov.f32", ZERO) for _ in range(4)] for _ in range(shape.nt)] for _ in range(shape.mt)]
    ahead = shape.stages - 1
    issued = k.u("mov.u32", blocks)

    def fetch(stage):
        skip = k.label("DRY")
        k.jump(skip, k.pred("eq.u32", issued, 0))
        weights.fetch(stage)
        inputs.fetch(stage)
        k.into(issued, "sub.u32", issued, shape.depth)
        k.place(skip)
        k.emit("cp.async.commit_group")

    for stage in range(ahead):
        fetch(stage)
    left, loop, end = k.u("mov.u32", blocks), k.label("RING"), k.label("END")
    k.place(loop)
    for stage in range(shape.stages):
        k.emit(f"cp.async.wait_group {ahead - 1}")
        k.barrier()
        fetch((stage + ahead) % shape.stages)
        compute_stage(k, shape, weights, inputs, accs, stage, active)
        k.into(left, "sub.u32", left, shape.depth)
        k.jump(end, k.pred("eq.u32", left, 0))
    k.jump(loop)
    k.place(end)
    k.emit("cp.async.wait_group 0")
    return accs


def each_output(warp, first_token, limit, active=None):
    """Yield (n, column, token, valid) for the token columns a lane owns."""
    k = warp.k
    base = k.sat(k.sat(first_token, warp.n, 8 * warp.shape.nt), warp.quad, 2)
    for n in range(warp.shape.nt):
        if active and n:
            k.leave(f"!{active[n]}")
        for c in range(2):
            token = k.u("add.u32", base, 8 * n + c)
            yield n, c, token, k.pred("lt.u32", token, limit)


def gated(k, gate, up):
    return k.f("mul.rn.f32", silu(k, gate), up)
