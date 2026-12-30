"""Output selection."""

from ptx import ALL_LANES, Kernel, lane_id, pointers, words

LOWEST = "0fFF7FFFFF"
THREADS, BATCH = 1024, 8


def order_key(k, value):
    """Unsigned key with the same order as the float. Signed zeros compare equal."""
    bits = k.op("b32", "mov.b32", k.f("add.rn.f32", value, "0f00000000"))
    sign = k.op("b32", "shr.s32", bits, 31)
    return k.op("b32", "xor.b32", bits, k.op("b32", "or.b32", sign, "0x80000000"))


def tie_rank(k, index):
    """argmax_f32's tree prefers the lowest bit-reversed thread, then the lowest index."""
    thread = k.u("shr.u32", k.u("brev.b32", k.u("and.b32", index, 255)), 24)
    return k.u("or.b32", k.u("shl.b32", thread, 24), k.u("shr.u32", index, 8))


def argmax():
    k = Kernel("fast_argmax", "argmax_f32 for fewer than 2^24 values. gridDim=1, blockDim=1024.",
               pointers("logits", "out") + words("n"))
    tx, lane, n = k.u("mov.u32", "%tid.x"), lane_id(k), k.arg["n"]
    shared = k.alloc("best", 8)
    leader = k.pred("eq.u32", tx, 0)
    k.store(shared, 0, space="shared", kind="u32", when=leader)
    k.store(shared, "0xffffffff", 4, space="shared", kind="u32", when=leader)
    k.barrier()
    best, best_i, i = k.f("mov.f32", LOWEST), k.u("mov.u32", 0), k.u("mov.u32", tx)
    base = k.at(k.arg["logits"], tx, 4)
    loop, tail, done = k.label("SCAN"), k.label("TAIL"), k.label("SCANNED")
    k.place(loop)
    k.jump(tail, k.pred("ge.u32", k.u("add.u32", i, (BATCH - 1) * THREADS), n))
    values = [k.load(base, j * THREADS * 4, "global.nc") for j in range(BATCH)]
    for j, value in enumerate(values):
        better = k.pred("gt.f32", value, best)
        k.into(best, "mov.f32", value, when=better)
        k.into(best_i, "add.u32", i, j * THREADS, when=better)
    k.into(i, "add.u32", i, BATCH * THREADS)
    k.into(base, "add.u64", base, BATCH * THREADS * 4)
    k.jump(loop)
    k.place(tail)
    k.jump(done, k.pred("ge.u32", i, n))
    value = k.load(base, space="global.nc")
    better = k.pred("gt.f32", value, best)
    k.into(best, "mov.f32", value, when=better)
    k.into(best_i, "mov.u32", i, when=better)
    k.into(i, "add.u32", i, THREADS)
    k.into(base, "add.u64", base, THREADS * 4)
    k.jump(tail)
    k.place(done)

    key = order_key(k, best)
    warp_key = k.u("redux.sync.max.u32", key, ALL_LANES)
    first = k.pred("eq.u32", lane, 0)
    k.emit(f"@{first} red.shared.max.u32 [{shared}], {warp_key}")
    k.barrier()
    winner = k.both(k.pred("eq.u32", key, k.load(shared, space="shared", kind="u32")),
                    k.pred("gt.f32", best, LOWEST))
    rank = k.u("selp.u32", tie_rank(k, best_i), "0xffffffff", winner)
    warp_rank = k.u("redux.sync.min.u32", rank, ALL_LANES)
    k.emit(f"@{first} red.shared.min.u32 [{shared}+4], {warp_rank}")
    k.barrier()
    k.leave("!" + leader)
    rank = k.load(shared, 4, "shared", "u32")
    thread = k.u("shr.u32", k.u("brev.b32", k.u("shr.u32", rank, 24)), 24)
    index = k.u("or.b32", k.u("shl.b32", k.u("and.b32", rank, 0xffff), 8), thread)
    k.store(k.arg["out"], k.u("selp.u32", 0, index, k.pred("eq.u32", rank, "0xffffffff")), kind="u32")
    k.leave()
    return k


def kernels():
    return [argmax()]
