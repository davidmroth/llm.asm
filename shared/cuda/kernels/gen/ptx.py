"""A small PTX emitter with the arithmetic idioms of the reference kernels.

Every floating-point helper spells its instruction exactly as the reference
kernels do, so generated kernels round identically.
"""

import struct

ZERO, ONE = "0f00000000", "0f3F800000"
LOG2E, NEG_LOG2E = "0f3FB8AA3B", "0fBFB8AA3B"
ALL_LANES = "0xffffffff"
TYPE_PREFIX = {"pred": "p", "u32": "r", "s32": "i", "b32": "b", "u64": "d", "b16": "h", "f32": "f",
               "f64": "fd"}


def mem(base, offset=0):
    return f"[{base}+{offset}]" if offset else f"[{base}]"


def vec(regs):
    return "{" + ", ".join(regs) + "}"


class Kernel:
    def __init__(self, name, doc, params):
        """params: list of (type, name)."""
        self.name, self.doc, self.params = name, doc, params
        self.counts, self.shared, self.body, self.labels = {}, [], [], 0
        self.limits = ""
        self.arg = {}
        for kind, param in params:
            self.arg[param] = self.op(kind, f"ld.param.{kind}", f"[p_{param}]")

    def reg(self, kind):
        index = self.counts.get(kind, 0)
        self.counts[kind] = index + 1
        return f"%{TYPE_PREFIX[kind]}{index}"

    def regs(self, kind, count):
        return [self.reg(kind) for _ in range(count)]

    def emit(self, text):
        self.body.append(f"    {text};")

    def op(self, kind, opcode, *operands, when=None):
        target = self.reg(kind)
        self.into(target, opcode, *operands, when=when)
        return target

    def into(self, target, opcode, *operands, when=None):
        guard = f"@{when} " if when else ""
        self.emit(f"{guard}{opcode} " + ", ".join(str(o) for o in (target, *operands)))

    def u(self, opcode, *operands):
        return self.op("u32", opcode, *operands)

    def d(self, opcode, *operands):
        return self.op("u64", opcode, *operands)

    def f(self, opcode, *operands):
        return self.op("f32", opcode, *operands)

    def pred(self, condition, left, right):
        return self.op("pred", f"setp.{condition}", left, right)

    def both(self, left, right):
        return self.op("pred", "and.pred", left, right)

    def label(self, hint="L"):
        self.labels += 1
        return f"{hint}_{self.labels}"

    def place(self, label):
        self.body.append(f"{label}:")

    def jump(self, label, when=None):
        self.emit(f"{'@' + when + ' ' if when else ''}bra {label}")

    def leave(self, when=None):
        self.emit(f"{'@' + when + ' ' if when else ''}ret")

    def barrier(self):
        self.emit("bar.sync 0")

    def alloc(self, name, size):
        self.shared.append(f"    .shared .align 16 .b8 {name}[{size}];")
        return self.u("mov.u32", name)

    def at(self, base, index, stride):
        """64-bit address base + index * stride."""
        return self.d("mad.wide.u32", index, stride, base)

    def sat(self, base, index, stride):
        """32-bit shared address base + index * stride."""
        return self.u("mad.lo.u32", index, stride, base)

    def load(self, address, offset=0, space="global", kind="f32"):
        return self.op(kind, f"ld.{space}.{kind}", mem(address, offset))

    def load_vec(self, address, count, offset=0, space="global", kind="f32", reg=None, when=None):
        regs = self.regs(reg or kind, count)
        self.into(vec(regs), f"ld.{space}.v{count}.{kind}", mem(address, offset), when=when)
        return regs

    def store(self, address, value, offset=0, space="global", kind="f32", when=None):
        self.into(mem(address, offset), f"st.{space}.{kind}", value, when=when)

    def render(self):
        params = ",\n".join(f"    .param .{kind} p_{name}" for kind, name in self.params)
        decls = [f"    .reg .{kind} %{TYPE_PREFIX[kind]}<{count}>;" for kind, count in self.counts.items()]
        doc = "\n".join(f"// {line}" for line in self.doc.splitlines())
        return "\n".join([doc, f".visible .entry {self.name}(", params, f") {self.limits}".rstrip(), "{", *self.shared, *decls,
                          *self.body, "}", ""])


def pointers(*names):
    return [("u64", name) for name in names]


def words(*names):
    return [("u32", name) for name in names]


def lane_id(k):
    return k.u("mov.u32", "%laneid")


def shuffle(k, value, mask, kind="f32"):
    return k.op(kind, "shfl.sync.bfly.b32", value, mask, 31, ALL_LANES)


def broadcast(k, value, lane, kind="f32"):
    return k.op(kind, "shfl.sync.idx.b32", value, lane, 31, ALL_LANES)


def butterfly(k, value, opcode="add.f32", start=16, kind="f32"):
    """In-place warp reduction in the reference order."""
    mask = start
    while mask:
        k.into(value, opcode, value, shuffle(k, value, mask, kind))
        mask //= 2
    return value


def sigmoid(k, value):
    scaled = k.f("mul.rn.f32", value, NEG_LOG2E)
    power = k.f("ex2.approx.f32", scaled)
    return k.f("rcp.approx.f32", k.f("add.f32", power, ONE))


def silu(k, value):
    return k.f("mul.rn.f32", value, sigmoid(k, value))


def quantize(k, value):
    """quantize_q8_0 for one warp. Returns (q, scale, bias)."""
    peak = butterfly(k, k.f("abs.f32", value), "max.f32")
    scale = k.f("div.rn.f32", peak, "0f42FE0000")
    positive = k.pred("gt.f32", peak, ZERO)
    inverse = k.f("selp.f32", k.f("div.rn.f32", "0f42FE0000", peak), ZERO, positive)
    q = k.op("s32", "cvt.rni.s32.f32", k.f("mul.rn.f32", value, inverse))
    total = k.op("s32", "redux.sync.add.s32", q, ALL_LANES)
    bias = k.f("mul.rn.f32", k.f("mul.rn.f32", k.f("cvt.rn.f32.s32", total), scale), "0fC1000000")
    return q, scale, bias


def q8_slot(k, lane):
    """Byte offset of a lane inside the even/odd-paired Q8 layout."""
    group = k.u("and.b32", lane, 24)
    odd = k.u("shl.b32", k.u("and.b32", lane, 1), 2)
    inner = k.u("shr.u32", k.u("and.b32", lane, 7), 1)
    return k.u("or.b32", k.u("or.b32", group, odd), inner)


def store_q8(k, block, lane, quantized, xq, xmeta, space="global"):
    q, scale, bias = quantized
    address = k.at if space == "global" else k.sat
    add = (lambda a, b: k.d("add.u64", a, k.d("cvt.u64.u32", b))) if space == "global" else \
        (lambda a, b: k.u("add.u32", a, b))
    k.store(add(address(xq, block, 32), q8_slot(k, lane)), q, space=space, kind="s8")
    k.store(address(xmeta, block, 8), vec([scale, bias]), space=space, kind="v2.f32",
            when=k.pred("eq.u32", lane, 0))


def load_q8(k, xq, xmeta, index=0, space="global.nc", when=None):
    """Load Q8 block `index` after the lane's own block pointers."""
    values = k.load_vec(xq, 4, index * 32, space, "u32", "b32", when) + \
        k.load_vec(xq, 4, index * 32 + 16, space, "u32", "b32", when)
    scale, bias = k.load_vec(xmeta, 2, index * 8, space, when=when)
    return values, scale, bias


def load_q4(k, wq, ws, index=0, when=None):
    weights = k.load_vec(wq, 4, index * 16, "global.nc", "u32", "b32", when)
    half = k.op("b16", "ld.global.nc.b16", mem(ws, index * 2), when=when)
    return weights, half


def q4_dot(k, weight, activation):
    """(dot(q4, q8) * sx + x_bias, sw) exactly as gemv_q4_0_dp4a."""
    (weights, half), (values, scale, bias) = weight, activation
    total = "0"
    for index, word in enumerate(weights):
        low = k.op("b32", "and.b32", word, "0x0f0f0f0f")
        high = k.op("b32", "and.b32", k.op("b32", "shr.u32", word, 4), "0x0f0f0f0f")
        total = k.op("s32", "dp4a.s32.s32", low, values[2 * index], total)
        total = k.op("s32", "dp4a.s32.s32", high, values[2 * index + 1], total)
    scaled = k.f("fma.rn.f32", k.f("cvt.rn.f32.s32", total), scale, bias)
    return scaled, k.f("cvt.f32.f16", half)


def accumulate_q4(k, acc, weight, activation):
    scaled, sw = q4_dot(k, weight, activation)
    k.into(acc, "fma.rn.f32", scaled, sw, acc)


def store_row(k, y, row, value, lane):
    k.store(k.at(y, row, 4), value, when=k.pred("eq.u32", lane, 0))


def f32_literal(value):
    return "0f" + struct.pack(">f", value).hex().upper()
