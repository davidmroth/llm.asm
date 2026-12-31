"""Causal convolution split across time."""

from ptx import Kernel, pointers, silu, words

THREADS, SPAN, BATCH = 128, 64, 8


def conv(dilation):
    history = 3 * dilation
    k = Kernel(f"pf_conv_d{dilation}",
               f"conv1d_silu_batched for ks=4, dil={dilation}, B>={history}, dim multiple of {THREADS}.\n"
               f"gridDim=(dim/{THREADS}, ceil(B/{SPAN})), blockDim=({THREADS}).",
               pointers("x", "state", "w", "out") + words("B", "dim", "ks", "dil"))
    channel = k.sat(k.u("mov.u32", "%tid.x"), k.u("mov.u32", "%ctaid.x"), THREADS)
    start = k.u("mul.lo.u32", k.u("mov.u32", "%ctaid.y"), SPAN)
    weights = k.load_vec(k.at(k.arg["w"], channel, 16), 4, 0, "global.nc")
    stride = k.d("mul.wide.u32", k.arg["dim"], 4)
    offset = k.d("mul.wide.u32", k.u("mad.lo.u32", start, k.arg["dim"], channel), 4)
    source, target = k.d("add.u64", k.arg["x"], offset), k.d("add.u64", k.arg["out"], offset)
    window = k.regs("f32", history)
    later, run = k.label("LATER"), k.label("RUN")
    k.jump(later, k.pred("ne.u32", start, 0))
    # Only the first span reads the old history, so it alone replaces it.
    state = k.at(k.arg["state"], channel, 4 * history)
    tail = k.at(k.arg["x"], k.u("mad.lo.u32", k.u("sub.u32", k.arg["B"], history), k.arg["dim"], channel), 4)
    for i, value in enumerate(window):
        k.into(value, "ld.global.f32", f"[{state}+{4 * i}]")
        k.store(state, k.load(tail), 4 * i)
        k.into(tail, "add.u64", tail, stride)
    k.jump(run)
    k.place(later)
    before = k.d("sub.u64", source, k.d("mul.lo.u64", stride, history))
    for value in window:
        k.into(value, "ld.global.f32", f"[{before}]")
        k.into(before, "add.u64", before, stride)
    k.place(run)
    left = k.u("min.u32", k.u("sub.u32", k.arg["B"], start), SPAN)

    def step(inputs, outputs, value):
        acc = k.f("mul.rn.f32", value, weights[3])
        for tap in range(3):
            k.into(acc, "fma.rn.f32", window[tap * dilation], weights[tap], acc)
        k.store(outputs, silu(k, acc))
        for i in range(history - 1):
            k.into(window[i], "mov.f32", window[i + 1])
        k.into(window[-1], "mov.f32", value)
        k.into(inputs, "add.u64", inputs, stride)
        k.into(outputs, "add.u64", outputs, stride)

    many, one, done = k.label("MANY"), k.label("ONE"), k.label("DONE")
    k.place(many)
    k.jump(one, k.pred("lt.u32", left, BATCH))
    ahead, values = k.d("mov.u64", source), []
    for _ in range(BATCH):
        values.append(k.load(ahead))
        k.into(ahead, "add.u64", ahead, stride)
    for value in values:
        step(source, target, value)
    k.into(left, "sub.u32", left, BATCH)
    k.jump(many)
    k.place(one)
    k.jump(done, k.pred("eq.u32", left, 0))
    step(source, target, k.load(source))
    k.into(left, "sub.u32", left, 1)
    k.jump(one)
    k.place(done)
    k.leave()
    return k


def kernels():
    return [conv(1), conv(3)]
