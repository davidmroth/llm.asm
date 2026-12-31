"""Pipelined Q4_0 projections and grouped expert projections."""

from prefill_tensor import Inputs, Shape, Warp, Weights, each_output, gated, main_loop, split
from ptx import Kernel, pointers, words

INPUTS = pointers("wq", "ws", "xq", "xm")


def rounded_pitch(k, rows):
    return k.u("and.b32", k.u("add.u32", rows, 31), "0xffffffe0")


def grouped_tile(k, group=4):
    """(row tile, token tile) with `group` token tiles of one row tile adjacent."""
    x, y = k.u("mov.u32", "%ctaid.x"), k.u("mov.u32", "%ctaid.y")
    width, height = k.u("mov.u32", "%nctaid.x"), k.u("mov.u32", "%nctaid.y")
    whole = k.pred("lt.u32", y, k.u("and.b32", height, hex(0x100000000 - group)))
    inner = k.u("mad.lo.u32", k.u("and.b32", y, group - 1), width, x)
    tile, offset = split(k, inner, group)
    k.into(x, "mov.u32", tile, when=whole)
    k.into(y, "or.b32", k.u("and.b32", y, hex(0x100000000 - group)), offset, when=whole)
    return x, y


def describe(reference, shape, rows):
    return (f"{reference} with a {shape.stages}-stage pipeline.\n"
            f"Rows are a multiple of {rows} and blocks of {shape.depth}. "
            f"gridDim=(rows/{rows}, token tiles), blockDim=(32,{shape.warps}).")


def output_address(k, out, token, width, row):
    return k.at(out, k.u("mad.lo.u32", token, width, row), 4)


def dense(name, shape):
    k = Kernel(name, describe("gemm_q4_0_tc", shape, shape.rows), INPUTS + pointers("y") + words("M", "B", "nb"))
    warp = Warp(k, shape)
    tile, group = grouped_tile(k)
    first_row, first_token = k.u("mul.lo.u32", tile, shape.rows), k.u("mul.lo.u32", group, shape.tokens)
    pitch = rounded_pitch(k, k.arg["B"])
    last = k.u("sub.u32", pitch, 1)
    weights = Weights(warp, lambda r: k.u("add.u32", first_row, r), k.arg["nb"])
    inputs = Inputs(warp, lambda t: (k.u("min.u32", k.u("add.u32", first_token, t), last), None), pitch)
    accs = main_loop(k, shape, weights, inputs, k.arg["nb"])
    row = k.sat(k.u("add.u32", first_row, warp.gid), warp.m, 16 * shape.mt)
    for n, c, token, valid in each_output(warp, first_token, k.arg["B"]):
        address = output_address(k, k.arg["y"], token, k.arg["M"], row)
        for m in range(shape.mt):
            for h in range(2):
                k.store(address, accs[m][n][2 * h + c], (16 * m + 8 * h) * 4, when=valid)
    k.leave()
    return k


class Task:
    """One group of up to 32 assignments that share an expert."""

    def __init__(self, k, shape, rows):
        self.warp = Warp(k, shape)
        tile, index = grouped_tile(k)
        k.leave(k.pred("ge.u32", index, k.load(k.arg["tasks"], 0, "global.nc", "u32")))
        self.expert, self.first, self.end, _ = k.load_vec(k.at(k.arg["tasks"], index, 16), 4, 16,
                                                          "global.nc", "u32")
        self.first_row = k.u("mul.lo.u32", tile, rows)
        self.pitch = rounded_pitch(k, k.arg["rows"])
        self.active = [k.pred("lt.u32", k.u("add.u32", self.first, 8 * n), self.end) for n in range(shape.nt)]
        self.last = k.u("sub.u32", self.end, 1)
        self.row = k.sat(k.u("add.u32", self.first_row, self.warp.gid), self.warp.m, rows // shape.wm)

    def slot(self, token):
        k = self.warp.k
        slot = k.u("add.u32", self.first, token)
        return k.u("min.u32", slot, self.last), k.pred("ge.u32", slot, self.end)


def gate_up(name, shape):
    rows = shape.rows // 2
    k = Kernel(name, describe("moe_gate_up_grouped_tc", shape, rows),
               INPUTS + pointers("tasks", "tokens", "out") + words("inter", "nb", "rows"))
    task, inter = Task(k, shape, rows), k.arg["inter"]
    origin = k.u("mad.lo.u32", task.expert, k.u("shl.b32", inter, 1), task.first_row)

    def row_of(r):
        warp, local = split(k, r, 32)
        half, inner = split(k, local, 16)
        return k.u("mad.lo.u32", half, inter, k.sat(k.u("add.u32", origin, inner), warp, 16))

    def source_of(t):
        slot, skip = task.slot(t)
        return k.load(k.at(k.arg["tokens"], slot, 4), 0, "global.nc", "u32"), skip

    accs = main_loop(k, shape, Weights(task.warp, row_of, k.arg["nb"]), Inputs(task.warp, source_of, task.pitch),
                     k.arg["nb"], task.active)
    for n, c, slot, valid in each_output(task.warp, task.first, task.end, task.active):
        address = output_address(k, k.arg["out"], slot, inter, task.row)
        for h in range(2):
            k.store(address, gated(k, accs[0][n][2 * h + c], accs[1][n][2 * h + c]), 32 * h, when=valid)
    k.leave()
    return k


def down(name, shape):
    k = Kernel(name, describe("moe_down_grouped_tc", shape, shape.rows),
               INPUTS + pointers("tasks", "origin", "weights", "out") + words("hidden", "nb", "rows"))
    task, hidden = Task(k, shape, shape.rows), k.arg["hidden"]
    origin = k.u("mad.lo.u32", task.expert, hidden, task.first_row)
    weights = Weights(task.warp, lambda r: k.u("add.u32", origin, r), k.arg["nb"])
    accs = main_loop(k, shape, weights, Inputs(task.warp, task.slot, task.pitch), k.arg["nb"], task.active)
    for n, c, slot, valid in each_output(task.warp, task.first, task.end, task.active):
        k.leave(f"!{valid}")
        target = k.load(k.at(k.arg["origin"], slot, 4), 0, "global.nc", "u32")
        weight = k.load(k.at(k.arg["weights"], slot, 4), 0, "global.nc")
        address = output_address(k, k.arg["out"], target, hidden, task.row)
        for m in range(shape.mt):
            for h in range(2):
                k.store(address, k.f("mul.rn.f32", accs[m][n][2 * h + c], weight), (16 * m + 8 * h) * 4)
    k.leave()
    return k


def kernels():
    wide = Shape(wm=2, wn=2, mt=2, stages=2)
    return [dense("pf_project", wide), dense("pf_project_short", Shape(wm=2, wn=2, mt=2, depth=2)),
            gate_up("pf_gate_up", Shape(mt=2, stages=2)), down("pf_down", Shape(mt=2, stages=2))]
