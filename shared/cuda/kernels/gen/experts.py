"""Expert selection for the Flash Next shape."""

from ptx import ALL_LANES, LOG2E, ZERO, Kernel, butterfly, lane_id, pointers, words

EXPERTS, TOPK = 512, 10


def router():
    """One warp holds all 512 scores in registers."""
    k = Kernel("fast_router", "moe_router_topk for 512 experts and top 10. gridDim=1, blockDim=32.",
               pointers("logits", "ids", "weights") + words("nexp", "topk"))
    lane = lane_id(k)
    base = k.at(k.arg["logits"], lane, 4)
    logits = [k.load(base, i * 128) for i in range(EXPERTS // 32)]
    peak = k.f("mov.f32", "0fFF7FFFFF")
    for logit in logits:
        k.into(peak, "max.f32", peak, logit)
    butterfly(k, peak, "max.f32")
    scores = [k.f("ex2.approx.f32", k.f("mul.rn.f32", k.f("sub.f32", logit, peak), LOG2E)) for logit in logits]
    total, my_id, my_score = k.f("mov.f32", ZERO), k.u("mov.u32", 0), k.f("mov.f32", ZERO)
    for rank in range(TOPK):
        best, best_id = k.f("mov.f32", "0fBF800000"), k.u("mov.u32", "0xffffffff")
        for i, score in enumerate(scores):
            better = k.pred("gt.f32", score, best)
            k.into(best, "mov.f32", score, when=better)
            k.into(best_id, "add.u32", lane, i * 32, when=better)
        bits = k.op("b32", "mov.b32", k.f("max.f32", best, ZERO))
        winner = k.u("redux.sync.max.u32", bits, ALL_LANES)
        candidate = k.u("selp.u32", best_id, "0xffffffff", k.pred("eq.u32", bits, winner))
        chosen = k.u("redux.sync.min.u32", candidate, ALL_LANES)
        value = k.f("mov.b32", winner)
        for i, score in enumerate(scores):
            k.into(score, "mov.f32", "0fBF800000", when=k.pred("eq.u32", chosen, k.u("add.u32", lane, i * 32)))
        mine = k.pred("eq.u32", lane, rank)
        k.into(my_id, "mov.u32", chosen, when=mine)
        k.into(my_score, "mov.f32", value, when=mine)
        k.into(total, "add.f32", total, value)
    k.leave(k.pred("ge.u32", lane, TOPK))
    k.store(k.at(k.arg["ids"], lane, 4), my_id, kind="u32")
    k.store(k.at(k.arg["weights"], lane, 4), k.f("div.rn.f32", my_score, total))
    k.leave()
    return k


def kernels():
    return [router()]
