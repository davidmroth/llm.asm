#!/usr/bin/env python3
"""
test_prefill_kernels.py — Numerical unit tests & RTX 3090 micro-benchmarks
for Tensor-Core Q4_0 GEMM, grouped MoE TC kernels, and deltanet_prefill_chunk.
"""

import ctypes
import math
import os
import numpy as np

lib = ctypes.CDLL("libcuda.so.1")
assert lib.cuInit(0) == 0
dev = ctypes.c_int()
assert lib.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0


KERNEL_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "shared", "cuda", "kernels"))


def load_mod(*names: str):
    raw = b"".join(open(os.path.join(KERNEL_DIR, n), "rb").read() for n in names) + b"\x00"
    m = ctypes.c_void_p()
    log = ctypes.create_string_buffer(8192)
    opts = (ctypes.c_int * 2)(5, 6)
    vals = (ctypes.c_void_p * 2)(ctypes.cast(log, ctypes.c_void_p), 8192)
    rc = lib.cuModuleLoadDataEx(ctypes.byref(m), raw, 2, opts, vals)
    assert rc == 0, f"JIT failed for {names}: {rc}\n{log.value.decode()}"
    return m


def get_fn(mods, name: str):
    fn = ctypes.c_void_p()
    seq = mods if isinstance(mods, (list, tuple)) else (mods,)
    for m in seq:
        if lib.cuModuleGetFunction(ctypes.byref(fn), m, name.encode()) == 0:
            return fn
    raise AssertionError(f"Kernel not found: {name}")


def alloc_upload(arr: np.ndarray) -> ctypes.c_uint64:
    arr = np.ascontiguousarray(arr)
    d = ctypes.c_uint64()
    assert lib.cuMemAlloc_v2(ctypes.byref(d), ctypes.c_size_t(arr.nbytes)) == 0
    assert lib.cuMemcpyHtoD_v2(d, arr.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(arr.nbytes)) == 0
    return d


def alloc_empty(nbytes: int) -> ctypes.c_uint64:
    d = ctypes.c_uint64()
    assert lib.cuMemAlloc_v2(ctypes.byref(d), ctypes.c_size_t(nbytes)) == 0
    return d


def download(d: ctypes.c_uint64, shape, dtype=np.float32) -> np.ndarray:
    out = np.empty(shape, dtype=dtype)
    assert lib.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), d, ctypes.c_size_t(out.nbytes)) == 0
    return out


def free_dptr(*ptrs):
    for p in ptrs:
        assert lib.cuMemFree_v2(p) == 0


def launch(fn, grid, block, args):
    params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    rc = lib.cuLaunchKernel(
        fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, params, None
    )
    assert rc == 0, f"cuLaunchKernel failed: {rc}"
    assert lib.cuCtxSynchronize() == 0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def quantize_q4_0_split(w: np.ndarray):
    orig = w.shape
    K = orig[-1]
    M = int(np.prod(orig[:-1]))
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32)
    amax = np.max(np.abs(blocks), axis=2)
    scale_f16 = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(0.0)).astype(np.float16)
    scale_eff = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
    q_signed = np.clip(np.rint(blocks * inv_scale[:, :, None]), -8, 7).astype(np.int16)
    q_u4 = (q_signed + 8).astype(np.uint8).reshape(M, nb, 16, 2)
    packed = (q_u4[:, :, :, 0] | (q_u4[:, :, :, 1] << 4)).astype(np.uint8)
    deq = (q_signed.astype(np.float32) * scale_eff[:, :, None]).reshape(orig)
    return packed.reshape(orig[:-1] + (K // 2,)), scale_f16.view(np.uint16).reshape(orig[:-1] + (nb,)), deq


def quantize_q8_0_rowmajor_ref(x: np.ndarray) -> np.ndarray:
    B, K = x.shape
    nb = K // 32
    blocks = x.reshape(B, nb, 32).astype(np.float32)
    amax = np.max(np.abs(blocks), axis=2, keepdims=True)
    sx = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0))
    inv_sx = np.where(amax > 0.0, np.float32(127.0) / amax, np.float32(0.0))
    q = np.rint(blocks * inv_sx).astype(np.int32)
    return (q.astype(np.float32) * sx).reshape(B, K)


mod_tc = load_mod("gemm_q4_0_tc.ptx")
mod_domains = [
    load_mod("hyperconnection.ptx"),
    load_mod("deltanet.ptx"),
    load_mod("rotary.ptx", "attention.ptx"),
    load_mod("moe.ptx"),
]
mod_q4 = mod_domains
mod_pf = mod_domains
rng = np.random.default_rng(2026)


def alloc_blockmajor(rows, width):
    pitch = (rows + 31) & ~31
    return alloc_empty(pitch * width), alloc_empty(pitch * (width // 32) * 8)


def test_mixer_norm_outputs(gated=False):
    B, groups, dim = (35, 32, 128) if gated else (35, 4, 2048)
    x = rng.standard_normal((B, groups, dim)).astype(np.float32)
    x[0] = 0
    dx, dw = alloc_upload(x), alloc_upload(x[1])
    out = alloc_empty(x.nbytes)
    dq, dm = alloc_blockmajor(B, groups * dim)
    norm = get_fn(mod_pf, "rmsnorm_zero_centered_batched")
    args = [dx, dw, out, ctypes.c_uint32(B), ctypes.c_uint32(groups),
            ctypes.c_uint32(dim), ctypes.c_uint32(0), ctypes.c_float(1e-6)]
    if gated:
        norm = get_fn(mod_pf, "rmsnorm_gated_sigmoid_batched")
        args = [dx, dx, dw, out, ctypes.c_uint32(B), ctypes.c_uint32(groups),
                ctypes.c_uint32(dim), ctypes.c_float(1e-6)]
    threads = (128 if gated else 256, 1, 1)
    nb, pitch = groups * dim // 32, (B + 31) & ~31
    launch(norm, (groups, B, 1), threads, args + [dq, dm])
    if not gated:
        values = download(out, x.shape)
    packed = download(dq, (nb, pitch, 32), np.int8)[:, :B]
    meta = download(dm, (nb, pitch, 2))[:, :B]
    launch(norm, (groups, B, 1), threads, args + [ctypes.c_uint64(0)] * 2)
    if not gated:
        np.testing.assert_array_equal(values, download(out, x.shape))
    launch(get_fn(mod_tc, "quantize_q8_0_blockmajor"), (nb // 4, B, 1), (32, 4, 1), [
        out, dq, dm, ctypes.c_uint32(B), ctypes.c_uint32(nb), ctypes.c_float(0)
    ])
    np.testing.assert_array_equal(packed, download(dq, (nb, pitch, 32), np.int8)[:, :B])
    np.testing.assert_array_equal(meta, download(dm, (nb, pitch, 2))[:, :B])
    free_dptr(dx, dw, out, dq, dm)
    print(f"  [PASS] normalization outputs (gated={gated})")


def test_shared_injection():
    B, groups, dim = 5, 4, 259
    h, y, inj, shared, gate = [alloc_upload(rng.standard_normal(shape).astype(np.float32))
                               for shape in [(B, groups, dim), (B, dim), (B, groups), (B, dim), (B,)]]
    original = download(h, (B, groups, dim))
    reference = alloc_upload(original)
    grid, threads = (2, B, 1), (256, 1, 1)
    sizes = [ctypes.c_uint32(n) for n in (B, groups, dim)]
    inject = get_fn(mod_pf, "hc_inject_streams_batched")
    launch(inject, grid, threads, [h, y, inj, *sizes, shared, gate])
    launch(get_fn(mod_pf, "add_gated_vec_batched"), grid, threads,
           [y, shared, gate, sizes[0], sizes[2]])
    launch(inject, grid, threads, [reference, y, inj, *sizes, ctypes.c_uint64(0), gate])
    np.testing.assert_array_equal(download(h, original.shape), download(reference, original.shape))
    free_dptr(h, y, inj, shared, gate, reference)
    print("  [PASS] shared expert injection")


def test_fused_mix_quantization():
    B, width = 35, 256
    x = rng.standard_normal((B, width)).astype(np.float32)
    x[0] = 0
    dx = alloc_upload(x)
    dq, dm = alloc_blockmajor(B, width)
    quant = get_fn(mod_tc, "quantize_q8_0_blockmajor")

    def convert(scale):
        launch(quant, (2, B, 1), (32, 4, 1), [
            dx, dq, dm, ctypes.c_uint32(B), ctypes.c_uint32(width // 32), ctypes.c_float(scale)
        ])
        return download(dq, (8, 64, 32), np.int8)[:, :B], download(dm, (8, 64, 2))[:, :B]

    packed, _ = convert(0)
    blocks = x.reshape(B, 8, 32)
    peak = np.max(np.abs(blocks), axis=-1, keepdims=True)
    inv = np.divide(127, peak, out=np.zeros_like(peak), where=peak > 0)
    q = np.rint(blocks * inv).astype(np.int8).reshape(B, 8, 4, 8)
    expected = q[..., [0, 2, 4, 6, 1, 3, 5, 7]].reshape(B, 8, 32)
    np.testing.assert_array_equal(packed, expected.transpose(1, 0, 2))

    fused = convert(0.25)
    launch(get_fn(mod_pf, "hc_silu_scale_batched"), (B, 1, 1), (256, 1, 1), [
        dx, ctypes.c_uint32(B), ctypes.c_uint32(width), ctypes.c_float(0.25)
    ])
    for actual, expected in zip(fused, convert(0)):
        np.testing.assert_array_equal(actual, expected)
    free_dptr(dx, dq, dm)
    print("  [PASS] fused mix quantization")


def test_gemm_q4_0_tc():
    fn_qr = get_fn(mod_tc, "quantize_q8_0_blockmajor")
    fn_gm = get_fn(mod_tc, "gemm_q4_0_tc")

    for B, M, K in [(256, 2048, 2048), (13, 512, 2048), (256, 8192, 2048),
                    (109, 67, 288), (35, 256, 128), (56, 256, 8192), (96, 8192, 256)]:
        nb = K // 32
        x = (rng.standard_normal((B, K)) * 0.5).astype(np.float32)
        w = (rng.standard_normal((M, K)) * 0.05).astype(np.float32)
        wq, ws, w_deq = quantize_q4_0_split(w)
        x_deq = quantize_q8_0_rowmajor_ref(x)
        ref = x_deq @ w_deq.T

        dx, dwq, dws = alloc_upload(x), alloc_upload(wq), alloc_upload(ws)
        dxq, dxm = alloc_blockmajor(B, K)
        dy = alloc_empty(B * M * 4)

        launch(fn_qr, ((nb + 3) // 4, B, 1), (32, 4, 1), [dx, dxq, dxm, ctypes.c_uint32(B), ctypes.c_uint32(nb), ctypes.c_float(0)])
        args = [dwq, dws, dxq, dxm, dy, ctypes.c_uint32(M), ctypes.c_uint32(B), ctypes.c_uint32(nb)]
        launch(fn_gm, ((M + 63) // 64, (B + 31) // 32, 1), (32, 4, 1), args)

        got = download(dy, (B, M))
        if M == 8192 and K == 256:
            norm = alloc_upload(rng.standard_normal((B, M)).astype(np.float32))
            out = alloc_empty(B * 2048 * 4)
            launch(get_fn(mod_pf, "hc_mix_streams_batched"), (8, B, 1), (256, 1, 1), [
                norm, dy, out, ctypes.c_uint32(B), ctypes.c_uint32(4), ctypes.c_uint32(2048)
            ])
            expected = download(out, (B, 2048))
            lib.cuMemsetD8_v2(out, 0, expected.nbytes)
            launch(get_fn(mod_tc, "hc_up_mix_q4"), (128, B // 32, 1), (32, 4, 1),
                   [dwq, dws, dxq, dxm, out, ctypes.c_uint32(B), norm])
            np.testing.assert_array_equal(download(out, expected.shape), expected)
            free_dptr(norm, out)
        if M == 256 and B % 8 == 0 and nb % 2 == 0:
            lib.cuMemsetD8_v2(dy, 0, B * M * 4)
            launch(get_fn(mod_tc, "gemm_q4_0_narrow"), (M // 64, B // 8, 1), (32, 4, 1), args)
            np.testing.assert_array_equal(download(dy, (B, M)), got)
        free_dptr(dx, dwq, dws, dxq, dxm, dy)
        err = float(np.max(np.abs(got - ref)))
        assert err < 1e-3, f"gemm_q4_0_tc({B},{M},{K}) err={err}"
        print(f"  [PASS] gemm_q4_0_tc ({B}x{M}x{K}) max_err={err:.2e}")


def test_expert_schedule():
    # Idle experts, exact boundaries and one queue beyond the old 16 workers.
    counts = [0, 1, 31, 32, 33, 0, 1025, 64]
    ids = np.repeat(np.arange(len(counts), dtype=np.uint32), counts)
    total = len(ids)
    d_ids = alloc_upload(ids)
    d_weights = alloc_upload(np.ones(total, dtype=np.float32))
    tasks = alloc_empty((1 + len(counts) + total // 32) * 16)
    tokens, weights = alloc_empty(total * 4), alloc_empty(total * 4)
    original = alloc_empty(total * 4)
    launch(get_fn(mod_tc, "moe_bucket_tokens"), (1, 1, 1), (256, 1, 1), [
        d_ids, d_weights, tasks, tokens, weights, ctypes.c_uint32(total),
        ctypes.c_uint32(1), ctypes.c_uint32(len(counts)), original
    ])
    expected = []
    start = 0
    for expert, count in enumerate(counts):
        end = start + count
        expected.extend((expert, pos, end) for pos in range(start, end, 32))
        start = end
    table = download(tasks, (1 + len(expected), 4), np.uint32)
    assert table[0, 0] == len(expected)
    np.testing.assert_array_equal(table[1:, :3], expected)
    np.testing.assert_array_equal(np.sort(download(original, (total,), np.uint32)), np.arange(total))
    free_dptr(d_ids, d_weights, tasks, tokens, weights, original)
    print("  [PASS] load-balanced expert schedule")


def test_moe_grouped_tc(hid=2048, inter=512):
    B, nexp, topk = 257, 256, 8
    nb_h, nb_i = hid // 32, inter // 32
    x = (rng.standard_normal((B, hid)) * 0.5).astype(np.float32)
    exp_ids = np.array([rng.choice(nexp, size=topk, replace=False) for _ in range(B)], dtype=np.uint32)
    # Force a busy expert, including a partial ninth tile.
    exp_ids[~(exp_ids == 0).any(axis=1), 0] = 0
    exp_w = rng.uniform(0.05, 0.3, size=(B, topk)).astype(np.float32)
    exp_w /= np.sum(exp_w, axis=1, keepdims=True)

    w_gu = (rng.standard_normal((nexp, 2 * inter, hid)) * 0.04).astype(np.float32)
    w_dn = (rng.standard_normal((nexp, hid, inter)) * 0.04).astype(np.float32)
    gu_q, gu_s, gu_deq = quantize_q4_0_split(w_gu)
    dn_q, dn_s, dn_deq = quantize_q4_0_split(w_dn)

    # Exact Q4_0 x Q8_0 NumPy reference
    x_deq = quantize_q8_0_rowmajor_ref(x)
    ref = np.zeros((B, hid), dtype=np.float32)
    for t in range(B):
        for k in range(topk):
            e = exp_ids[t, k]
            w_t = exp_w[t, k]
            g = gu_deq[e, :inter] @ x_deq[t]
            u = gu_deq[e, inter:] @ x_deq[t]
            act = silu(g) * u
            act_q = quantize_q8_0_rowmajor_ref(act[None, :])[0]
            ref[t] += w_t * (dn_deq[e] @ act_q)

    dx = alloc_upload(x)
    deids, dew = alloc_upload(exp_ids), alloc_upload(exp_w)
    dguq, dgus = alloc_upload(gu_q), alloc_upload(gu_s)
    ddnq, ddns = alloc_upload(dn_q), alloc_upload(dn_s)

    dxq, dxm = alloc_blockmajor(B, hid)
    doff = alloc_empty((1 + nexp + B * topk // 32) * 16)
    dtok = alloc_empty(B * topk * 4)
    dsw = alloc_empty(B * topk * 4)
    dact = alloc_empty(B * topk * inter * 4)
    daxq, daxm = alloc_blockmajor(B * topk, inter)
    dout = alloc_empty(B * hid * 4)
    original = alloc_empty(B * topk * 4)
    partials = alloc_empty(B * topk * hid * 4)

    fn_qr = get_fn(mod_tc, "quantize_q8_0_blockmajor")
    fn_bk = get_fn(mod_tc, "moe_bucket_tokens")
    fn_gu = get_fn(mod_tc, "moe_gate_up_grouped_tc")
    fn_dn = get_fn(mod_tc, "moe_down_grouped_tc")

    launch(fn_qr, ((nb_h + 3) // 4, B, 1), (32, 4, 1), [dx, dxq, dxm, ctypes.c_uint32(B), ctypes.c_uint32(nb_h), ctypes.c_float(0)])
    launch(fn_bk, (1, 1, 1), (256, 1, 1), [deids, dew, doff, dtok, dsw, ctypes.c_uint32(B), ctypes.c_uint32(topk), ctypes.c_uint32(nexp), original])
    launch(fn_gu, ((inter + 63) // 64, nexp + B * topk // 32, 1), (32, 4, 1), [
        dguq, dgus, dxq, dxm, doff, dtok, dact, ctypes.c_uint32(inter), ctypes.c_uint32(nb_h), ctypes.c_uint32(B)
    ])
    launch(fn_qr, ((nb_i + 3) // 4, B * topk, 1), (32, 4, 1), [dact, daxq, daxm, ctypes.c_uint32(B * topk), ctypes.c_uint32(nb_i), ctypes.c_float(0)])
    launch(fn_dn, ((hid + 63) // 64, nexp + B * topk // 32, 1), (32, 4, 1), [
        ddnq, ddns, daxq, daxm, doff, original, dsw, partials, ctypes.c_uint32(hid), ctypes.c_uint32(nb_i), ctypes.c_uint32(B * topk)
    ])
    launch(get_fn(mod_tc, "sum_experts"), ((hid + 255) // 256, B, 1), (256, 1, 1), [
        partials, dout, ctypes.c_uint32(hid), ctypes.c_uint32(topk)
    ])

    got = download(dout, (B, hid))
    ordered = download(partials, (B, topk, hid))
    np.testing.assert_array_equal(got, np.add.accumulate(ordered, axis=1)[:, -1])
    free_dptr(original, partials)
    free_dptr(dx, deids, dew, dguq, dgus, ddnq, ddns, dxq, dxm, doff, dtok, dsw, dact, daxq, daxm, dout)
    err = float(np.max(np.abs(got - ref)))
    assert err < 1e-3, f"moe_grouped_tc err={err}"
    print(f"  [PASS] moe_grouped_tc (B={B}, 256E top-8) max_err={err:.2e}")


def test_deltanet_prefill_chunk():
    B, nkh, nvh, hd = 256, 16, 32, 128
    kdim, vdim = nkh * hd, nvh * hd
    qkv = (rng.standard_normal((B, 2 * kdim + vdim)) * 0.5).astype(np.float32)
    a = (rng.standard_normal((B, nvh)) * 0.5).astype(np.float32)
    b = (rng.standard_normal((B, nvh)) * 0.5).astype(np.float32)
    alog = (rng.standard_normal(nvh) * 0.5).astype(np.float32)
    dtbias = np.ones(nvh, dtype=np.float32)
    init_state = (rng.standard_normal((nvh, hd, hd)) * 0.05).astype(np.float32)

    state = init_state.copy()
    ref_out = np.zeros((B, nvh, hd), dtype=np.float32)
    for t in range(B):
        qt = qkv[t, :kdim].reshape(nkh, hd)
        kt = qkv[t, kdim : 2 * kdim].reshape(nkh, hd)
        vt = qkv[t, 2 * kdim :].reshape(nvh, hd)
        qt = qt / np.sqrt(np.sum(qt * qt, axis=-1, keepdims=True) + 1e-6) / math.sqrt(hd)
        kt = kt / np.sqrt(np.sum(kt * kt, axis=-1, keepdims=True) + 1e-6)
        q_rep = np.repeat(qt, nvh // nkh, axis=0)
        k_rep = np.repeat(kt, nvh // nkh, axis=0)
        beta = sigmoid(b[t])
        decay = np.exp(-np.exp(alog) * np.log1p(np.exp(a[t] + dtbias)))
        state = state * decay[:, None, None]
        kv_mem = np.einsum("hij,hi->hj", state, k_rep)
        delta = (vt - kv_mem) * beta[:, None]
        state = state + np.einsum("hi,hj->hij", k_rep, delta)
        ref_out[t] = np.einsum("hij,hi->hj", state, q_rep)

    dqkv, da, db = alloc_upload(qkv), alloc_upload(a), alloc_upload(b)
    dalog, ddt, dst = alloc_upload(alog), alloc_upload(dtbias), alloc_upload(init_state)
    dout = alloc_empty(B * vdim * 4)

    fn_dpc = get_fn(mod_q4, "deltanet_prefill_chunk")
    launch(fn_dpc, (nvh, hd // 32, 1), (32, 4, 1), [
        dqkv, da, db, dalog, ddt, dst, dout,
        ctypes.c_uint32(B), ctypes.c_uint32(nkh), ctypes.c_uint32(nvh), ctypes.c_uint32(hd)
    ])

    got_out = download(dout, (B, nvh, hd))
    got_st = download(dst, (nvh, hd, hd))
    free_dptr(dqkv, da, db, dalog, ddt, dst, dout)
    err_o = float(np.max(np.abs(got_out - ref_out)))
    err_s = float(np.max(np.abs(got_st - state)))
    assert err_o < 1e-4 and err_s < 1e-4, f"deltanet_prefill_chunk err_o={err_o}, err_s={err_s}"
    print(f"  [PASS] deltanet_prefill_chunk (B={B}) max_err_out={err_o:.2e}, max_err_state={err_s:.2e}")


def test_conv1d_silu_batched():
    B, dim, ks, dil = 64, 512, 4, 3
    slen = (ks - 1) * dil
    x = rng.standard_normal((B, dim)).astype(np.float32)
    st0 = rng.standard_normal((dim, slen)).astype(np.float32)
    w = (rng.standard_normal((dim, ks)) * 0.2).astype(np.float32)

    st = st0.copy()
    ref = np.zeros((B, dim), dtype=np.float32)
    for t in range(B):
        acc = x[t] * w[:, ks - 1]
        for tap in range(ks - 1):
            acc += st[:, tap * dil] * w[:, tap]
        ref[t] = silu(acc)
        st[:, :-1] = st[:, 1:]
        st[:, -1] = x[t]

    dx, dst, dw, do = alloc_upload(x), alloc_upload(st0), alloc_upload(w), alloc_empty(x.nbytes)
    launch(get_fn(mod_pf, "conv1d_silu_batched"), ((dim + 255) // 256, 1, 1), (256, 1, 1), [
        dx, dst, dw, do, ctypes.c_uint32(B), ctypes.c_uint32(dim), ctypes.c_uint32(ks), ctypes.c_uint32(dil)
    ])
    got, got_st = download(do, (B, dim)), download(dst, (dim, slen))
    free_dptr(dx, dst, dw, do)
    err_o = float(np.max(np.abs(got - ref)))
    err_s = float(np.max(np.abs(got_st - st)))
    assert err_o < 1e-5 and err_s < 1e-5, f"conv1d_silu_batched err_o={err_o}, err_s={err_s}"
    print(f"  [PASS] conv1d_silu_batched (B={B}, dil={dil}) err_o={err_o:.2e}, err_s={err_s:.2e}")


def test_qsa_subbatch_and_gqa_batched():
    sub_B, idx_nh, idx_hd, gbudget = 16, 4, 128, 512
    start_pos = 2199  # crosses threshold: pos=2199 -> ngrp=550 > 512
    max_seq = start_pos + sub_B
    max_groups = (max_seq + 3) // 4

    idx_q = rng.standard_normal((sub_B, idx_nh, idx_hd)).astype(np.float32)
    k_cache = (rng.standard_normal((max_groups, idx_hd)) * 0.2).astype(np.float16)

    dq, dkc = alloc_upload(idx_q), alloc_upload(k_cache)
    dsc = alloc_empty(sub_B * max_groups * 4)
    dtop = alloc_empty(sub_B * gbudget * 4)

    launch(get_fn(mod_pf, "qsa_score_groups_subbatch"), (256, 1, 1), (256, 1, 1), [
        dq, dkc, dsc, ctypes.c_uint32(start_pos), ctypes.c_uint32(sub_B),
        ctypes.c_uint32(idx_nh), ctypes.c_uint32(idx_hd), ctypes.c_uint32(gbudget), ctypes.c_uint32(max_groups)
    ])
    launch(get_fn(mod_pf, "qsa_topk_groups_subbatch"), (sub_B, 1, 1), (256, 1, 1), [
        dsc, dtop, ctypes.c_uint32(start_pos), ctypes.c_uint32(sub_B),
        ctypes.c_uint32(gbudget), ctypes.c_uint32(max_groups)
    ])

    got_sc = download(dsc, (sub_B, max_groups))
    got_top = download(dtop, (sub_B, gbudget), dtype=np.uint32)
    free_dptr(dq, dkc, dsc)

    dots = np.einsum("shd,gd->shg", idx_q, k_cache.astype(np.float32))
    ref_sc = np.sum(np.maximum(dots, 0.0), axis=1) / math.sqrt(idx_hd)
    for s in range(sub_B):
        ng = (start_pos + s + 1) >> 2
        assert np.max(np.abs(got_sc[s, :ng] - ref_sc[s, :ng])) < 1e-4
        assert np.all(got_top[s] < ng) and len(np.unique(got_top[s])) == gbudget
        assert np.array_equal(np.sort(got_sc[s, got_top[s]]), np.sort(got_sc[s, :ng])[-gbudget:])

    # Test gqa_attention_q4_sparse_batched using those exact selected groups
    nh, nkvh, hd = 16, 2, 256
    q = rng.standard_normal((sub_B, nh, hd)).astype(np.float32)
    gate = rng.standard_normal((sub_B, nh, hd)).astype(np.float32)
    k_fp = rng.standard_normal((max_seq, nkvh, hd)).astype(np.float32)
    v_fp = rng.standard_normal((max_seq, nkvh, hd)).astype(np.float32)
    kq, ks, kdeq = quantize_q4_0_split(k_fp.reshape(max_seq * nkvh, hd))
    vq, vs, vdeq = quantize_q4_0_split(v_fp.reshape(max_seq * nkvh, hd))
    kdeq = kdeq.reshape(max_seq, nkvh, hd)
    vdeq = vdeq.reshape(max_seq, nkvh, hd)

    ref_out = np.zeros((sub_B, nh, hd), dtype=np.float32)
    for s in range(sub_B):
        seq_s = start_pos + s + 1
        ng = seq_s >> 2
        sel = np.concatenate([
            (got_top[s, :, None] * 4 + np.arange(4, dtype=np.uint32)[None, :]).reshape(-1),
            np.arange(ng * 4, seq_s, dtype=np.uint32),
        ])
        for h in range(nh):
            kvh = h // (nh // nkvh)
            sc = (kdeq[sel, kvh, :] @ q[s, h]) / math.sqrt(hd)
            w = np.exp(sc - np.max(sc))
            w /= np.sum(w)
            ref_out[s, h] = (w @ vdeq[sel, kvh, :]) * sigmoid(gate[s, h])

    dq_g, dg = alloc_upload(q), alloc_upload(gate)
    dkq, dks, dvq, dvs = alloc_upload(kq), alloc_upload(ks), alloc_upload(vq), alloc_upload(vs)
    do = alloc_empty(q.nbytes)
    launch(get_fn(mod_pf, "gqa_attention_q4_sparse_batched"), (nkvh, sub_B, 1), (32, 8, 1), [
        dq_g, dg, dkq, dks, dvq, dvs, dtop, do, ctypes.c_uint32(start_pos),
        ctypes.c_uint32(sub_B), ctypes.c_uint32(nh), ctypes.c_uint32(nkvh),
        ctypes.c_uint32(hd), ctypes.c_uint32(gbudget)
    ])
    got_out = download(do, (sub_B, nh, hd))
    free_dptr(dtop, dq_g, dg, dkq, dks, dvq, dvs, do)
    err = float(np.max(np.abs(got_out - ref_out)))
    cos = float(np.dot(got_out.ravel(), ref_out.ravel()) / (np.linalg.norm(got_out) * np.linalg.norm(ref_out) + 1e-12))
    assert err < 5e-3 and cos > 0.9999, f"gqa_attention_q4_sparse_batched err={err}, cos={cos}"
    print(f"  [PASS] qsa_subbatch + gqa_batched (sub_B={sub_B}, pos={start_pos}) max_err={err:.2e}, cos={cos:.6f}")


def test_qsa_tc_pipeline():
    B, sub_B, idx_nh, idx_hd, rdim, gbudget = 64, 64, 4, 128, 64, 512
    start_pos = 2196  # divisible by 4, crosses gbudget -> 549..565 groups
    max_seq = start_pos + B + 4
    max_groups = (max_seq + 3) // 4
    theta, eps = 1000000.0, 1e-6

    qk = rng.standard_normal((B, idx_nh + 1, idx_hd)).astype(np.float32)
    q_ln = rng.standard_normal(idx_hd).astype(np.float32) * 0.1
    k_ln = rng.standard_normal(idx_hd).astype(np.float32) * 0.1
    k_cache = (rng.standard_normal((max_groups, idx_hd)) * 0.2).astype(np.float16)
    tail = np.zeros(idx_hd, dtype=np.float32)

    def apply_norm_rope(x, w, pos):
        inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        y = x * inv * (w + 1.0)
        rh = rdim // 2
        inv_f = 1.0 / (theta ** (np.arange(0, rdim, 2, dtype=np.float32) / rdim))
        ang = np.float32(pos) * inv_f
        c, s = np.cos(ang), np.sin(ang)
        x0, x1 = y[..., :rh], y[..., rh:rdim]
        out = y.copy()
        out[..., :rh] = x0 * c - x1 * s
        out[..., rh:rdim] = x1 * c + x0 * s
        return out

    q_ref = np.stack([apply_norm_rope(qk[t, :idx_nh], q_ln, start_pos + t) for t in range(B)], axis=0).astype(np.float16)
    kc_ref = k_cache.copy()
    for grp in range(start_pos >> 2, (start_pos + B) >> 2):
        t0 = grp * 4 - start_pos
        mean_k = np.mean(qk[t0:t0 + 4, idx_nh], axis=0)
        kc_ref[grp] = apply_norm_rope(mean_k, k_ln, grp * 4).astype(np.float16)

    dqk, dqln, dkln = alloc_upload(qk), alloc_upload(q_ln), alloc_upload(k_ln)
    dq16 = alloc_empty(B * idx_nh * idx_hd * 2)
    dtail, dkc = alloc_upload(tail), alloc_upload(k_cache)
    dsc = alloc_empty(sub_B * max_groups * 4)

    launch(get_fn(mod_pf, "qsa_indexer_prep_q_f16"), (idx_nh, B, 1), (128, 1, 1), [
        dqk, dqln, dq16, ctypes.c_uint32(start_pos), ctypes.c_uint32(B),
        ctypes.c_uint32(idx_nh), ctypes.c_uint32(idx_hd), ctypes.c_uint32(rdim),
        ctypes.c_float(theta), ctypes.c_float(eps), ctypes.c_uint64(0)
    ])
    launch(get_fn(mod_pf, "qsa_indexer_prep_k_only"), (1, 1, 1), (128, 1, 1), [
        dqk, dkln, dtail, dkc, ctypes.c_uint32(start_pos), ctypes.c_uint32(B),
        ctypes.c_uint32(idx_nh), ctypes.c_uint32(idx_hd), ctypes.c_uint32(rdim),
        ctypes.c_float(theta), ctypes.c_float(eps), ctypes.c_uint64(0)
    ])
    max_ngrp = (start_pos + sub_B) >> 2
    launch(get_fn(mod_pf, "qsa_score_groups_tc"), ((max_ngrp + 31) // 32, (sub_B + 15) // 16, 1), (32, 4, 1), [
        dq16, dkc, dsc, ctypes.c_uint32(start_pos), ctypes.c_uint32(sub_B),
        ctypes.c_uint32(idx_nh), ctypes.c_uint32(idx_hd), ctypes.c_uint32(gbudget), ctypes.c_uint32(max_groups)
    ])

    got_q = download(dq16, (B, idx_nh, idx_hd), dtype=np.float16)
    got_kc = download(dkc, (max_groups, idx_hd), dtype=np.float16)
    got_sc = download(dsc, (sub_B, max_groups))
    free_dptr(dqk, dqln, dkln, dq16, dtail, dkc, dsc)

    err_q = float(np.max(np.abs(got_q.astype(np.float32) - q_ref.astype(np.float32))))
    err_k = float(np.max(np.abs(got_kc.astype(np.float32) - kc_ref.astype(np.float32))))
    dots = np.einsum("shd,gd->shg", got_q.astype(np.float32), got_kc.astype(np.float32))
    ref_sc = np.sum(np.maximum(dots, 0.0), axis=1) / math.sqrt(idx_hd)
    err_sc = 0.0
    for s in range(sub_B):
        ng = (start_pos + s + 1) >> 2
        err_sc = max(err_sc, float(np.max(np.abs(got_sc[s, :ng] - ref_sc[s, :ng]))))
    assert err_q < 2e-2 and err_k < 2e-2 and err_sc < 5e-3, f"QSA TC err_q={err_q}, err_k={err_k}, err_sc={err_sc}"
    print(f"  [PASS] qsa_prep_f16 + qsa_score_groups_tc (sub_B={sub_B}, pos={start_pos}) err_q={err_q:.2e}, err_sc={err_sc:.2e}")


def bench_prefill(B: int = 1024):
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    lib.cuEventCreate(ctypes.byref(ev0), 0)
    lib.cuEventCreate(ctypes.byref(ev1), 0)

    def bench_call(fn, gx, gy, bx, by, args, setup=None, iters=20):
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        for _ in range(5):
            if setup:
                setup()
            lib.cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, None, params, None)
        lib.cuCtxSynchronize()
        lib.cuEventRecord(ev0, None)
        for _ in range(iters):
            if setup:
                setup()
            lib.cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, None, params, None)
        lib.cuEventRecord(ev1, None)
        lib.cuEventSynchronize(ev1)
        ms = ctypes.c_float()
        lib.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1)
        return ms.value / iters

    fn_qr = get_fn(mod_tc, "quantize_q8_0_blockmajor")
    fn_gm = get_fn(mod_tc, "gemm_q4_0_tc")
    fn_bk = get_fn(mod_tc, "moe_bucket_tokens")
    fn_gu = get_fn(mod_tc, "moe_gate_up_grouped_tc")
    fn_dn = get_fn(mod_tc, "moe_down_grouped_tc")
    fn_dpc = get_fn(mod_q4, "deltanet_prefill_chunk")

    # 1. Realistic Qwen4 Linear Layer GEMMs (M=8192,4096,2048; K=2048,4096) + MoE + DeltaNet
    dx = alloc_empty(B * 8192 * 4)
    dxq, dxm = alloc_blockmajor(B, 8192)
    dwq = alloc_empty(256 * 1024 * 1024)
    dws = alloc_empty(256 * 1024 * 64 * 2)
    dy = alloc_empty(B * 8192 * 4)
    lib.cuMemsetD8_v2(dx, 0, B * 8192 * 4)
    lib.cuMemsetD8_v2(dwq, 0x88, 256 * 1024 * 1024)
    lib.cuMemsetD8_v2(dws, 0x3C, 256 * 1024 * 64 * 2)
    lib.cuMemsetD8_v2(dy, 0, B * 8192 * 4)

    ms_in_qkv = bench_call(fn_gm, 8192 // 64, B // 32, 32, 4, [dwq, dws, dxq, dxm, dy, ctypes.c_uint32(8192), ctypes.c_uint32(B), ctypes.c_uint32(64)])
    ms_in_z   = bench_call(fn_gm, 4096 // 64, B // 32, 32, 4, [dwq, dws, dxq, dxm, dy, ctypes.c_uint32(4096), ctypes.c_uint32(B), ctypes.c_uint32(64)])
    ms_out_p  = bench_call(fn_gm, 2048 // 64, B // 32, 32, 4, [dwq, dws, dxq, dxm, dy, ctypes.c_uint32(2048), ctypes.c_uint32(B), ctypes.c_uint32(128)])
    ms_sh     = 2 * bench_call(fn_gm, 1024 // 64, B // 32, 32, 4, [dwq, dws, dxq, dxm, dy, ctypes.c_uint32(1024), ctypes.c_uint32(B), ctypes.c_uint32(64)])
    ms_hc     = (
        bench_call(get_fn(mod_tc, "gemm_q4_0_narrow"), 256 // 64, B // 8, 32, 4, [dwq, dws, dxq, dxm, dy, ctypes.c_uint32(256), ctypes.c_uint32(B), ctypes.c_uint32(256)])
        + bench_call(fn_gm, 8192 // 64, B // 32, 32, 4, [dwq, dws, dxq, dxm, dy, ctypes.c_uint32(8192), ctypes.c_uint32(B), ctypes.c_uint32(8)])
    )
    ms_q = bench_call(fn_qr, 16, B, 32, 4, [dx, dxq, dxm, ctypes.c_uint32(B), ctypes.c_uint32(64), ctypes.c_float(0)])

    # 2. MoE grouped B=256
    exp_ids = np.array([rng.choice(256, size=8, replace=False) for _ in range(B)], dtype=np.uint32)
    exp_w = np.full((B, 8), 0.125, dtype=np.float32)
    deids, dew = alloc_upload(exp_ids), alloc_upload(exp_w)
    doff, dtok, dsw = alloc_empty((257 + B * 8 // 32) * 16), alloc_empty(B * 8 * 4), alloc_empty(B * 8 * 4)
    dact = alloc_empty(B * 8 * 512 * 4)
    daxq, daxm = alloc_blockmajor(B * 8, 512)
    original = alloc_empty(B * 8 * 4)
    partials = alloc_empty(B * 8 * 2048 * 4)
    bucket_args = [deids, dew, doff, dtok, dsw, ctypes.c_uint32(B), ctypes.c_uint32(8), ctypes.c_uint32(256), original]
    launch(fn_bk, (1, 1, 1), (256, 1, 1), bucket_args)
    ms_bk = bench_call(fn_bk, 1, 1, 256, 1, bucket_args)
    ms_mgu = bench_call(fn_gu, 512 // 64, 256 + B * 8 // 32, 32, 4, [dwq, dws, dxq, dxm, doff, dtok, dact, ctypes.c_uint32(512), ctypes.c_uint32(64), ctypes.c_uint32(B)])
    ms_mdn = bench_call(fn_dn, 2048 // 64, 256 + B * 8 // 32, 32, 4, [dwq, dws, daxq, daxm, doff, original, dsw, partials, ctypes.c_uint32(2048), ctypes.c_uint32(16), ctypes.c_uint32(B * 8)])
    ms_mdn += bench_call(get_fn(mod_tc, "sum_experts"), 8, B, 256, 1, [partials, dy, ctypes.c_uint32(2048), ctypes.c_uint32(8)])
    free_dptr(original, partials)

    # 3. DeltaNet chunk B=256
    dqkv = alloc_upload(np.zeros((B, 8192), dtype=np.float32))
    da = alloc_upload(np.zeros((B, 32), dtype=np.float32))
    db = alloc_upload(np.zeros((B, 32), dtype=np.float32))
    dalog = alloc_upload(np.zeros(32, dtype=np.float32))
    ddt = alloc_upload(np.ones(32, dtype=np.float32))
    dst = alloc_upload(np.zeros((32, 128, 128), dtype=np.float32))
    dout = alloc_empty(B * 4096 * 4)
    ms_dpc = bench_call(fn_dpc, 32, 4, 32, 4, [dqkv, da, db, dalog, ddt, dst, dout, ctypes.c_uint32(B), ctypes.c_uint32(16), ctypes.c_uint32(32), ctypes.c_uint32(128)])
    nchk_b = (B + 31) // 32
    dwy_w, dwy_u = alloc_empty(32 * B * 128 * 2), alloc_empty(32 * B * 128 * 2)
    dwy_q, dwy_k = alloc_empty(32 * B * 128 * 2), alloc_empty(32 * B * 128 * 2)
    dwy_m, dwy_g = alloc_empty(32 * nchk_b * 32 * 32 * 2), alloc_empty(32 * nchk_b * 4)
    fn_wyp, fn_wyr = get_fn(mod_pf, "deltanet_wy_prep"), get_fn(mod_pf, "deltanet_wy_recur_tc")
    ms_wyp = bench_call(fn_wyp, 32, nchk_b, 32, 4, [
        dqkv, da, db, dalog, ddt, dwy_w, dwy_u, dwy_q, dwy_k, dwy_m, dwy_g,
        ctypes.c_uint32(B), ctypes.c_uint32(16), ctypes.c_uint32(32), ctypes.c_uint32(128)
    ])
    ms_wyr = bench_call(fn_wyr, 32, 4, 32, 4, [
        dwy_w, dwy_u, dwy_q, dwy_k, dwy_m, dwy_g, dst, dout,
        ctypes.c_uint32(B), ctypes.c_uint32(32), ctypes.c_uint32(128)
    ])
    free_dptr(dwy_w, dwy_u, dwy_q, dwy_k, dwy_m, dwy_g)

    # 4. 50K GQA Flash TC + QSA block scoring/topk (B=1024, start_pos=49152, gbudget=2048)
    spos_50k, max_seq_50k, gbud = 49152, 50176, 2048
    max_grp_50k = (max_seq_50k + 3) // 4
    num_qb = (B + 15) // 16
    max_ng_blk = (spos_50k + ((B - 1) & ~15)) >> 2
    dq16_b = alloc_empty(B * 4 * 128 * 2)
    dkc_b = alloc_empty(max_grp_50k * 128 * 2)
    dsc_b = alloc_empty(num_qb * max_grp_50k * 4)
    dtop_b = alloc_empty(num_qb * gbud * 4)
    lib.cuMemsetD8_v2(dq16_b, 0x3C, B * 4 * 128 * 2)
    lib.cuMemsetD8_v2(dkc_b, 0x3C, max_grp_50k * 128 * 2)
    ms_qsa_b = bench_call(get_fn(mod_pf, "qsa_score_blocks_tc"), (max_ng_blk + 31) // 32, num_qb, 32, 4, [
        dq16_b, dkc_b, dsc_b, ctypes.c_uint32(spos_50k), ctypes.c_uint32(B),
        ctypes.c_uint32(4), ctypes.c_uint32(128), ctypes.c_uint32(gbud), ctypes.c_uint32(max_grp_50k)
    ])
    ms_topk_b = bench_call(get_fn(mod_pf, "qsa_topk_blocks"), num_qb, 1, 256, 1, [
        dsc_b, dtop_b, ctypes.c_uint32(spos_50k), ctypes.c_uint32(num_qb),
        ctypes.c_uint32(gbud), ctypes.c_uint32(max_grp_50k)
    ])
    dq_50 = alloc_empty(B * 16 * 256 * 4)
    dg_50 = alloc_empty(B * 16 * 256 * 4)
    dkq_50 = alloc_empty(max_seq_50k * 2 * 8 * 16)
    dks_50 = alloc_empty(max_seq_50k * 2 * 8 * 2)
    dvq_50 = alloc_empty(max_seq_50k * 2 * 8 * 16)
    dvs_50 = alloc_empty(max_seq_50k * 2 * 8 * 2)
    do_50 = alloc_empty(B * 16 * 256 * 4)
    lib.cuMemsetD8_v2(dtop_b, 0, num_qb * gbud * 4)
    ms_gqa_tc = bench_call(get_fn(mod_pf, "gqa_flash_q4_sparse_tc"), 16 // 4, num_qb, 32, 4, [
        dq_50, dg_50, dkq_50, dks_50, dvq_50, dvs_50, dtop_b, do_50,
        ctypes.c_uint32(spos_50k), ctypes.c_uint32(B), ctypes.c_uint32(16),
        ctypes.c_uint32(2), ctypes.c_uint32(256), ctypes.c_uint32(gbud)
    ])

    per_layer_ms = ms_in_qkv + ms_in_z + ms_out_p + ms_sh + 2 * ms_hc + 4 * ms_q + ms_bk + ms_mgu + ms_mdn + 0.75 * (ms_wyp + ms_wyr) + 0.25 * (ms_qsa_b + ms_topk_b + ms_gqa_tc)
    chunk_ms = 40 * per_layer_ms
    tps = (B * 1000.0) / chunk_ms
    print(f"\n=== RTX 3090 Prefill Kernel Micro-Benchmark (B={B} chunk) ===")
    print(f"  GEMM 8192x2048   : {ms_in_qkv:.3f} ms  ({(B*8192*2048*2 / (ms_in_qkv*1e9)):.2f} TOPS eff)")
    print(f"  GEMM 4096x2048   : {ms_in_z:.3f} ms")
    print(f"  GEMM 2048x4096   : {ms_out_p:.3f} ms")
    print(f"  2x HC Mixers     : {2*ms_hc:.3f} ms")
    print(f"  MoE (bucket+GU+D): {ms_bk + ms_mgu + ms_mdn:.3f} ms (bk={ms_bk:.3f}, gu={ms_mgu:.3f}, dn={ms_mdn:.3f})")
    print(f"  DeltaNet B={B}  : {ms_wyp + ms_wyr:.3f} ms (wy_prep={ms_wyp:.3f}, wy_recur={ms_wyr:.3f} vs serial={ms_dpc:.3f})")
    print(f"  QSA+FlashGQA 50K : {ms_qsa_b + ms_topk_b + ms_gqa_tc:.3f} ms (qsa={ms_qsa_b:.3f}, topk={ms_topk_b:.3f}, gqa_tc={ms_gqa_tc:.3f})")
    print(f"  ----------------------------------------------------")
    print(f"  Est. 40L B={B}  : {chunk_ms:.2f} ms => {tps:.0f} tok/s (50K TTFT ~ {50000/tps:.1f}s)")

    free_dptr(dq16_b, dkc_b, dsc_b, dtop_b, dq_50, dg_50, dkq_50, dks_50, dvq_50, dvs_50, do_50)
    free_dptr(dx, dxq, dxm, dwq, dws, dy, deids, dew, doff, dtok, dsw, dact, daxq, daxm, dqkv, da, db, dalog, ddt, dst, dout)


def test_gemm_f32_and_router_batched():
    B, M, K = 35, 256, 2048
    w = (rng.standard_normal((M, K)) * 0.1).astype(np.float32)
    x = rng.standard_normal((B, K)).astype(np.float32)
    ref = x @ w.T
    dw, dx, dy = alloc_upload(w), alloc_upload(x), alloc_empty(B * M * 4)
    launch(get_fn(mod_pf, "gemm_f32_batched"), ((M + 3) // 4, (B + 7) // 8, 1), (32, 4, 1), [
        dw, dx, dy, ctypes.c_uint32(M), ctypes.c_uint32(B), ctypes.c_uint32(K),
        ctypes.c_uint64(0), ctypes.c_uint64(0)
    ])
    got = download(dy, (B, M))
    err_g = float(np.max(np.abs(got - ref)))

    # Compare paired and four-expert scores with the generic result.
    for batch in (12, 16):
        lib.cuMemsetD8_v2(dy, 0, batch * M * 4)
        launch(get_fn(mod_pf, "gemm_f32_batched"), (M // 4, (batch + 7) // 8, 1), (32, 4, 1), [
            dw, dx, dy, ctypes.c_uint32(M), ctypes.c_uint32(batch), ctypes.c_uint32(K),
            ctypes.c_uint64(0), ctypes.c_uint64(0)
        ])
        np.testing.assert_array_equal(download(dy, (batch, M)), got[:batch])

    lib.cuMemsetD8_v2(dy, 0, 32 * M * 4)
    launch(get_fn(mod_pf, "router_scores_quad"), (16, 2, 1), (32, 4, 1), [dw, dx, dy])
    np.testing.assert_array_equal(download(dy, (32, M)), got[:32])

    topk = 8
    dids = alloc_empty(B * topk * 4)
    dew = alloc_empty(B * topk * 4)
    launch(get_fn(mod_pf, "moe_router_topk_batched"), (B, 1, 1), (256, 1, 1), [
        dy, dids, dew, ctypes.c_uint32(M), ctypes.c_uint32(topk)
    ])
    got_ids = download(dids, (B, topk), dtype=np.uint32)
    got_w = download(dew, (B, topk))
    free_dptr(dw, dx, dy, dids, dew)

    ex = np.exp(ref - np.max(ref, axis=1, keepdims=True))
    probs = ex / np.sum(ex, axis=1, keepdims=True)
    max_w_err = 0.0
    for b in range(B):
        top_ref = np.argsort(-probs[b])[:topk]
        assert np.array_equal(got_ids[b], top_ref), f"router ids mismatch row {b}: {got_ids[b]} vs {top_ref}"
        w_ref = probs[b, top_ref] / np.sum(probs[b, top_ref])
        max_w_err = max(max_w_err, float(np.max(np.abs(got_w[b] - w_ref))))
    assert err_g < 1e-3 and max_w_err < 1e-5
    print(f"  [PASS] gemm_f32_batched(B={B}) + moe_router_topk_batched err={err_g:.2e}, w_err={max_w_err:.2e}")


def test_narrow_projections():
    for m, k in [(1, 2048), (4, 8192)]:
        batch = 23
        x = rng.standard_normal((batch, k)).astype(np.float32)
        w = (rng.standard_normal((m, k)) * 0.1).astype(np.float32)
        dw, dx, dy = alloc_upload(w), alloc_upload(x), alloc_empty(batch * m * 4)
        launch(get_fn(mod_pf, "gemm_f32_batched"), (1, batch, 1), (32, 4, 1), [
            dw, dx, dy, ctypes.c_uint32(m), ctypes.c_uint32(batch), ctypes.c_uint32(k),
            ctypes.c_uint64(0), ctypes.c_uint64(0)
        ])
        result = download(dy, (batch, m))
        free_dptr(dw, dx, dy)
        np.testing.assert_allclose(result, x @ w.T, atol=1e-4)
    batch, m, k = 12, 32, 2048
    dx = alloc_upload(rng.standard_normal((batch, k)).astype(np.float32))
    weights = [alloc_upload(rng.standard_normal((m, k)).astype(np.float32)) for _ in range(2)]
    outputs = [alloc_empty(batch * m * 4) for _ in weights]
    fn = get_fn(mod_pf, "gemm_f32_batched")
    dims = [ctypes.c_uint32(n) for n in (m, batch, k)]
    launch(fn, (8, batch // 4, 1), (32, 4, 1),
           [weights[0], dx, outputs[0], *dims, weights[1], outputs[1]])
    for w, y in zip(weights, outputs):
        paired = download(y, (batch, m))
        launch(fn, (8, 2, 1), (32, 4, 1), [w, dx, y, *dims, ctypes.c_uint64(0), ctypes.c_uint64(0)])
        np.testing.assert_array_equal(paired, download(y, (batch, m)))
    free_dptr(dx, *weights, *outputs)
    print("  [PASS] narrow and paired projections")


def test_router_ties():
    logits = np.zeros((2, 67), dtype=np.float32)
    logits[1, [1, 33, 64]] = 1000
    dx = alloc_upload(logits)
    ids, weights = alloc_empty(2 * 8 * 4), alloc_empty(2 * 8 * 4)
    launch(get_fn(mod_pf, "moe_router_topk_batched"), (2, 1, 1), (256, 1, 1), [
        dx, ids, weights, ctypes.c_uint32(67), ctypes.c_uint32(8)
    ])
    selected = download(ids, (2, 8), dtype=np.uint32)
    scores = download(weights, (2, 8))
    free_dptr(dx, ids, weights)
    np.testing.assert_array_equal(selected, [range(8), [1, 33, 64, 0, 2, 3, 4, 5]])
    np.testing.assert_allclose(scores, [[1/8] * 8, [1/3] * 3 + [0] * 5])
    print("  [PASS] router ties and zero probabilities")


def test_gqa_flash_q4_sparse_tc():
    # 1) Dense unaligned B=27, start_pos=0
    nh, nkvh, hd = 16, 2, 256
    for case_name, B, start_pos, gbudget in [
        ("dense_pos0_B27", 27, 0, 2048),
        ("sparse_pos8500_B32", 32, 8500, 2048),
    ]:
        max_seq = start_pos + B
        num_qblks = (B + 15) // 16
        q = (rng.standard_normal((B, nh, hd)) * 0.5).astype(np.float32)
        gate = rng.standard_normal((B, nh, hd)).astype(np.float32)
        k_fp = (rng.standard_normal((max_seq, nkvh, hd)) * 0.5).astype(np.float32)
        v_fp = (rng.standard_normal((max_seq, nkvh, hd)) * 0.5).astype(np.float32)
        kq, ks, kdeq = quantize_q4_0_split(k_fp.reshape(max_seq * nkvh, hd))
        vq, vs, vdeq = quantize_q4_0_split(v_fp.reshape(max_seq * nkvh, hd))
        kdeq = kdeq.reshape(max_seq, nkvh, hd)
        vdeq = vdeq.reshape(max_seq, nkvh, hd)

        dtop = ctypes.c_void_p(0)
        got_top = None
        if start_pos >> 2 > gbudget:
            idx_nh, idx_hd = 4, 128
            max_groups = (max_seq + 3) // 4
            idx_q16 = (rng.standard_normal((B, idx_nh, idx_hd)) * 0.3).astype(np.float16)
            k_cache = (rng.standard_normal((max_groups, idx_hd)) * 0.3).astype(np.float16)
            dq16, dkc = alloc_upload(idx_q16), alloc_upload(k_cache)
            dsc = alloc_empty(num_qblks * max_groups * 4)
            dtop = alloc_empty(num_qblks * gbudget * 4)
            last_pos0 = start_pos + ((B - 1) & ~15)
            max_ngrp_blk = last_pos0 >> 2
            launch(get_fn(mod_pf, "qsa_score_blocks_tc"), ((max_ngrp_blk + 31) // 32, num_qblks, 1), (32, 4, 1), [
                dq16, dkc, dsc, ctypes.c_uint32(start_pos), ctypes.c_uint32(B),
                ctypes.c_uint32(idx_nh), ctypes.c_uint32(idx_hd), ctypes.c_uint32(gbudget), ctypes.c_uint32(max_groups)
            ])
            launch(get_fn(mod_pf, "qsa_topk_blocks"), (num_qblks, 1, 1), (256, 1, 1), [
                dsc, dtop, ctypes.c_uint32(start_pos), ctypes.c_uint32(num_qblks),
                ctypes.c_uint32(gbudget), ctypes.c_uint32(max_groups)
            ])
            got_sc = download(dsc, (num_qblks, max_groups))
            got_top = download(dtop, (num_qblks, gbudget), dtype=np.uint32)
            free_dptr(dq16, dkc, dsc)

            dots = np.einsum("shd,gd->shg", idx_q16.astype(np.float32), k_cache.astype(np.float32))
            tok_sc = np.sum(np.maximum(dots, 0.0), axis=1) / math.sqrt(idx_hd)
            for qb in range(num_qblks):
                pos0 = start_pos + qb * 16
                ng_pre = pos0 >> 2
                s0, s1 = qb * 16, min(B, (qb + 1) * 16)
                ref_blk_sc = np.max(tok_sc[s0:s1, :ng_pre], axis=0)
                sc_err = float(np.max(np.abs(got_sc[qb, :ng_pre] - ref_blk_sc)))
                assert sc_err < 5e-3, f"qsa_score_blocks_tc qb={qb} sc_err={sc_err}"
                assert np.all(got_top[qb] < ng_pre) and len(np.unique(got_top[qb])) == gbudget
                assert np.array_equal(np.sort(got_sc[qb, got_top[qb]]), np.sort(got_sc[qb, :ng_pre])[-gbudget:])

        ref_out = np.zeros((B, nh, hd), dtype=np.float32)
        for s in range(B):
            qb = s // 16
            pos0 = start_pos + qb * 16
            ng_pre = pos0 >> 2
            pos = start_pos + s
            if got_top is not None and ng_pre > gbudget:
                sel = np.concatenate([
                    (got_top[qb, :, None] * 4 + np.arange(4, dtype=np.uint32)[None, :]).reshape(-1),
                    np.arange(ng_pre * 4, pos + 1, dtype=np.uint32),
                ])
            else:
                sel = np.arange(0, pos + 1, dtype=np.uint32)
            for h in range(nh):
                kvh = h // (nh // nkvh)
                sc = (kdeq[sel, kvh, :] @ q[s, h]) / math.sqrt(hd)
                w = np.exp(sc - np.max(sc))
                w /= np.sum(w)
                ref_out[s, h] = (w @ vdeq[sel, kvh, :]) * sigmoid(gate[s, h])

        dq_g, dg = alloc_upload(q), alloc_upload(gate)
        dkq, dks, dvq, dvs = alloc_upload(kq), alloc_upload(ks), alloc_upload(vq), alloc_upload(vs)
        do = alloc_empty(q.nbytes)
        launch(get_fn(mod_pf, "gqa_flash_q4_sparse_tc"), (nh // 4, num_qblks, 1), (32, 4, 1), [
            dq_g, dg, dkq, dks, dvq, dvs, dtop, do, ctypes.c_uint32(start_pos),
            ctypes.c_uint32(B), ctypes.c_uint32(nh), ctypes.c_uint32(nkvh),
            ctypes.c_uint32(hd), ctypes.c_uint32(gbudget)
        ])
        got_out = download(do, (B, nh, hd))
        if dtop.value:
            free_dptr(dtop)
        free_dptr(dq_g, dg, dkq, dks, dvq, dvs, do)
        err = float(np.max(np.abs(got_out - ref_out)))
        cos = float(np.dot(got_out.ravel(), ref_out.ravel()) / (np.linalg.norm(got_out) * np.linalg.norm(ref_out) + 1e-12))
        assert err < 5e-3 and cos > 0.9999, f"{case_name} err={err}, cos={cos}"
        print(f"  [PASS] gqa_flash_q4_sparse_tc ({case_name}) max_err={err:.2e}, cos={cos:.6f}")


def test_deltanet_wy_tc():
    nkh, nvh, hd = 16, 32, 128
    qkv_dim = (2 * nkh + nvh) * hd
    fn_ref = get_fn(mod_q4, "deltanet_prefill_chunk")
    fn_prep = get_fn(mod_pf, "deltanet_wy_prep")
    fn_rec = get_fn(mod_pf, "deltanet_wy_recur_tc")

    # Exercise each eight-row copy boundary and both sides of a chunk pair.
    for B in [256, 73, 33, 40, 48, 56, 63, 64, 65]:
        nchunks = (B + 31) // 32
        qkv = (rng.standard_normal((B, qkv_dim)) * 0.4).astype(np.float32)
        a_arr = (rng.standard_normal((B, nvh)) * 0.3).astype(np.float32)
        b_arr = (rng.standard_normal((B, nvh)) * 0.5).astype(np.float32)
        alog = np.full(nvh, -1.5, dtype=np.float32)
        dtbias = np.zeros(nvh, dtype=np.float32)
        s0 = (rng.standard_normal((nvh, hd, hd)) * 0.1).astype(np.float32)

        dqkv, da, db = alloc_upload(qkv), alloc_upload(a_arr), alloc_upload(b_arr)
        dal, ddt = alloc_upload(alog), alloc_upload(dtbias)
        dst_ref, dout_ref = alloc_upload(s0), alloc_empty(B * nvh * hd * 4)
        dst_wy, dout_wy = alloc_upload(s0), alloc_empty(B * nvh * hd * 4)

        dw = alloc_empty(nvh * B * hd * 2)
        du = alloc_empty(nvh * B * hd * 2)
        dqd = alloc_empty(nvh * B * hd * 2)
        dkd = alloc_empty(nvh * B * hd * 2)
        dm = alloc_empty(nvh * nchunks * 32 * 32 * 2)
        dgexp = alloc_empty(nvh * nchunks * 4)

        launch(fn_ref, (nvh, 4, 1), (32, 4, 1), [
            dqkv, da, db, dal, ddt, dst_ref, dout_ref,
            ctypes.c_uint32(B), ctypes.c_uint32(nkh), ctypes.c_uint32(nvh), ctypes.c_uint32(hd)
        ])
        launch(fn_prep, (nvh, nchunks, 1), (32, 4, 1), [
            dqkv, da, db, dal, ddt, dw, du, dqd, dkd, dm, dgexp,
            ctypes.c_uint32(B), ctypes.c_uint32(nkh), ctypes.c_uint32(nvh), ctypes.c_uint32(hd)
        ])
        launch(fn_rec, (nvh, 4, 1), (32, 4, 1), [
            dw, du, dqd, dkd, dm, dgexp, dst_wy, dout_wy,
            ctypes.c_uint32(B), ctypes.c_uint32(nvh), ctypes.c_uint32(hd)
        ])

        out_ref, st_ref = download(dout_ref, (B, nvh, hd)), download(dst_ref, (nvh, hd, hd))
        out_wy, st_wy = download(dout_wy, (B, nvh, hd)), download(dst_wy, (nvh, hd, hd))
        free_dptr(dqkv, da, db, dal, ddt, dst_ref, dout_ref, dst_wy, dout_wy, dw, du, dqd, dkd, dm, dgexp)

        err_o = float(np.max(np.abs(out_wy - out_ref)))
        err_s = float(np.max(np.abs(st_wy - st_ref)))
        cos_o = float(np.dot(out_wy.ravel(), out_ref.ravel()) / (np.linalg.norm(out_wy) * np.linalg.norm(out_ref) + 1e-12))
        assert err_o < 5e-3 and err_s < 5e-3 and cos_o > 0.9999, f"WY B={B} err_o={err_o}, err_s={err_s}, cos={cos_o}"
        print(f"  [PASS] deltanet_wy_tc (B={B}) max_err_out={err_o:.2e}, max_err_state={err_s:.2e}, cos={cos_o:.6f}")


if __name__ == "__main__":
    print("=== Running Qwen4 Prefill Kernel Parity Tests on RTX 3090 ===")
    test_gemm_q4_0_tc()
    test_fused_mix_quantization()
    test_mixer_norm_outputs()
    test_mixer_norm_outputs(gated=True)
    test_shared_injection()
    test_expert_schedule()
    test_moe_grouped_tc()
    # Partial groups of four scales in both expert calculations.
    test_moe_grouped_tc(hid=288, inter=96)
    # Only a subset of warps has output rows, but all must supply input blocks.
    test_moe_grouped_tc(hid=160, inter=160)
    test_deltanet_prefill_chunk()
    test_conv1d_silu_batched()
    test_qsa_subbatch_and_gqa_batched()
    test_qsa_tc_pipeline()
    test_gqa_flash_q4_sparse_tc()
    test_deltanet_wy_tc()
    test_gemm_f32_and_router_batched()
    test_narrow_projections()
    test_router_ties()
    print("=== ALL PREFILL KERNEL PARITY TESTS PASSED! ===")
    bench_prefill(1024)
