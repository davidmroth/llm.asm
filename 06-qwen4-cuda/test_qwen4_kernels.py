#!/usr/bin/env python3
"""
test_qwen4_kernels.py — Numerical unit tests for all Qwen4 sm_86 PTX kernels
against exact NumPy reference formulas from HuggingFace modeling_qwen4_moe.py.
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


def _load_ptx(*names: str) -> ctypes.c_void_p:
    raw = b"".join(open(os.path.join(KERNEL_DIR, n), "rb").read() for n in names) + b"\x00"
    m = ctypes.c_void_p()
    assert lib.cuModuleLoadData(ctypes.byref(m), raw) == 0
    return m


MODULES = [
    _load_ptx("hyperconnection.ptx"),
    _load_ptx("deltanet.ptx"),
    _load_ptx("rotary.ptx", "attention.ptx"),
    _load_ptx("moe.ptx"),
]


def get_fn(name: str):
    fn = ctypes.c_void_p()
    for m in MODULES:
        if lib.cuModuleGetFunction(ctypes.byref(fn), m, name.encode()) == 0:
            return fn
    raise AssertionError(f"Kernel not found in domain modules: {name}")


def alloc_upload(arr: np.ndarray) -> ctypes.c_uint64:
    arr = np.ascontiguousarray(arr)
    dptr = ctypes.c_uint64()
    assert lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(arr.nbytes)) == 0
    assert lib.cuMemcpyHtoD_v2(dptr, arr.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(arr.nbytes)) == 0
    return dptr


def alloc_empty(nbytes: int) -> ctypes.c_uint64:
    dptr = ctypes.c_uint64()
    assert lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(nbytes)) == 0
    return dptr


def download(dptr: ctypes.c_uint64, shape, dtype=np.float32) -> np.ndarray:
    out = np.empty(shape, dtype=dtype)
    assert lib.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), dptr, ctypes.c_size_t(out.nbytes)) == 0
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


rng = np.random.default_rng(1234)


def test_rmsnorm_zero_centered():
    G, D, eps = 4, 2048, 1e-6
    x = rng.standard_normal((G, D)).astype(np.float32)
    w = rng.standard_normal((G, D)).astype(np.float32) * 0.1
    ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * (1.0 + w)
    dx, dw, do = alloc_upload(x), alloc_upload(w), alloc_empty(x.nbytes)
    launch(get_fn("rmsnorm_zero_centered"), (G, 1, 1), (256, 1, 1),
           [dx, dw, do, ctypes.c_uint32(D), ctypes.c_uint32(0), ctypes.c_float(eps)])
    got = download(do, (G, D))
    err = float(np.max(np.abs(got - ref)))
    free_dptr(dx, dw, do)
    assert err < 1e-4, f"rmsnorm_zero_centered err={err}"
    print(f"  [PASS] rmsnorm_zero_centered  max_err={err:.2e}")


def test_rmsnorm_gated_sigmoid():
    H, D, eps = 32, 128, 1e-6
    x = rng.standard_normal((H, D)).astype(np.float32)
    g = rng.standard_normal((H, D)).astype(np.float32)
    w = (1.0 + rng.standard_normal(D) * 0.1).astype(np.float32)
    ref = (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w) * sigmoid(g)
    dx, dg, dw, do = alloc_upload(x), alloc_upload(g), alloc_upload(w), alloc_empty(x.nbytes)
    launch(get_fn("rmsnorm_gated_sigmoid"), (H, 1, 1), (128, 1, 1),
           [dx, dg, dw, do, ctypes.c_uint32(D), ctypes.c_float(eps)])
    got = download(do, (H, D))
    err = float(np.max(np.abs(got - ref)))
    free_dptr(dx, dg, dw, do)
    assert err < 1e-4, f"rmsnorm_gated_sigmoid err={err}"
    print(f"  [PASS] rmsnorm_gated_sigmoid  max_err={err:.2e}")


def test_conv1d_silu_step():
    dim, ks, dil = 512, 4, 3
    slen = (ks - 1) * dil
    x = rng.standard_normal(dim).astype(np.float32)
    state = rng.standard_normal((dim, slen)).astype(np.float32)
    w = rng.standard_normal((dim, ks)).astype(np.float32) * 0.2
    acc = x * w[:, ks - 1]
    for t in range(ks - 1):
        acc += state[:, t * dil] * w[:, t]
    ref = silu(acc)
    dx, dst, dw, do = alloc_upload(x), alloc_upload(state), alloc_upload(w), alloc_empty(x.nbytes)
    launch(get_fn("conv1d_silu_step"), ((dim + 255) // 256, 1, 1), (256, 1, 1),
           [dx, dst, dw, do, ctypes.c_uint32(dim), ctypes.c_uint32(ks), ctypes.c_uint32(dil)])
    got = download(do, (dim,))
    got_st = download(dst, (dim, slen))
    err = float(np.max(np.abs(got - ref)))
    st_err = float(np.max(np.abs(got_st[:, -1] - x)))
    free_dptr(dx, dst, dw, do)
    assert err < 1e-4 and st_err == 0.0, f"conv1d err={err}, st_err={st_err}"
    print(f"  [PASS] conv1d_silu_step       max_err={err:.2e}")


def test_deltanet_step():
    nkh, nvh, hd = 16, 32, 128
    kdim = nkh * hd
    vdim = nvh * hd
    qkv = rng.standard_normal(2 * kdim + vdim).astype(np.float32)
    a = rng.standard_normal(nvh).astype(np.float32) * 0.5
    b = rng.standard_normal(nvh).astype(np.float32) * 0.5
    alog = rng.standard_normal(nvh).astype(np.float32) * 0.5
    dtbias = np.ones(nvh, dtype=np.float32)
    state = rng.standard_normal((nvh, hd, hd)).astype(np.float32) * 0.1

    # Exact NumPy reference matching torch_recurrent_gated_delta_rule
    q = qkv[:kdim].reshape(nkh, hd)
    k = qkv[kdim : 2 * kdim].reshape(nkh, hd)
    v = qkv[2 * kdim :].reshape(nvh, hd)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) / math.sqrt(hd)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q_rep = np.repeat(q, nvh // nkh, axis=0)
    k_rep = np.repeat(k, nvh // nkh, axis=0)
    beta = sigmoid(b)
    g = -np.exp(alog) * np.log1p(np.exp(a + dtbias))
    decay = np.exp(g)
    ref_state = state * decay[:, None, None]
    kv_mem = np.einsum("hij,hi->hj", ref_state, k_rep)
    delta = (v - kv_mem) * beta[:, None]
    ref_state = ref_state + np.einsum("hi,hj->hij", k_rep, delta)
    ref_out = np.einsum("hij,hi->hj", ref_state, q_rep)

    dqkv, da, db = alloc_upload(qkv), alloc_upload(a), alloc_upload(b)
    dalog, ddt, dst = alloc_upload(alog), alloc_upload(dtbias), alloc_upload(state)
    do = alloc_empty(vdim * 4)
    launch(get_fn("deltanet_step"), (nvh, 1, 1), (128, 1, 1),
           [dqkv, da, db, dalog, ddt, dst, do, ctypes.c_uint32(nkh), ctypes.c_uint32(nvh), ctypes.c_uint32(hd)])
    got_out = download(do, (nvh, hd))
    got_st = download(dst, (nvh, hd, hd))
    err_o = float(np.max(np.abs(got_out - ref_out)))
    err_s = float(np.max(np.abs(got_st - ref_state)))
    free_dptr(dqkv, da, db, dalog, ddt, dst, do)
    assert err_o < 1e-4 and err_s < 1e-4, f"deltanet err_o={err_o}, err_s={err_s}"
    print(f"  [PASS] deltanet_step          max_err_out={err_o:.2e}, max_err_state={err_s:.2e}")


def test_moe_router_topk():
    nexp, topk = 256, 8
    logits = rng.standard_normal(nexp).astype(np.float32)
    ex = np.exp(logits - np.max(logits))
    probs = ex / np.sum(ex)
    idx = np.argsort(-probs)[:topk]
    ref_w = probs[idx] / np.sum(probs[idx])

    dl = alloc_upload(logits)
    di, dw = alloc_empty(topk * 4), alloc_empty(topk * 4)
    launch(get_fn("moe_router_topk"), (1, 1, 1), (256, 1, 1),
           [dl, di, dw, ctypes.c_uint32(nexp), ctypes.c_uint32(topk)])
    got_i = download(di, (topk,), dtype=np.uint32)
    got_w = download(dw, (topk,), dtype=np.float32)
    free_dptr(dl, di, dw)
    assert np.array_equal(got_i, idx.astype(np.uint32)), f"router ids mismatch: {got_i} vs {idx}"
    err = float(np.max(np.abs(got_w - ref_w)))
    assert err < 1e-5, f"router weights err={err}"
    print(f"  [PASS] moe_router_topk        exact top-8 match, max_err_w={err:.2e}")


def test_gqa_attention_gated():
    nh, nkvh, hd, seq = 16, 2, 256, 17
    q = rng.standard_normal((nh, hd)).astype(np.float32)
    gate = rng.standard_normal((nh, hd)).astype(np.float32)
    kc = rng.standard_normal((seq, nkvh, hd)).astype(np.float32)
    vc = rng.standard_normal((seq, nkvh, hd)).astype(np.float32)

    ref = np.zeros((nh, hd), dtype=np.float32)
    for h in range(nh):
        kvh = h // (nh // nkvh)
        scores = (kc[:, kvh, :] @ q[h]) / math.sqrt(hd)
        w = np.exp(scores - np.max(scores))
        w /= np.sum(w)
        ref[h] = (w @ vc[:, kvh, :]) * sigmoid(gate[h])

    dq, dg, dkc, dvc = alloc_upload(q), alloc_upload(gate), alloc_upload(kc), alloc_upload(vc)
    dpos = alloc_upload(np.array([seq - 1], dtype=np.uint32))
    do = alloc_empty(q.nbytes)
    launch(get_fn("gqa_attention_gated"), (nh, 1, 1), (256, 1, 1),
           [dq, dg, dkc, dvc, do, dpos, ctypes.c_uint32(nh), ctypes.c_uint32(nkvh), ctypes.c_uint32(hd)])
    got = download(do, (nh, hd))
    err = float(np.max(np.abs(got - ref)))
    free_dptr(dq, dg, dkc, dvc, dpos, do)
    assert err < 1e-4, f"gqa_attention_gated err={err}"
    print(f"  [PASS] gqa_attention_gated    max_err={err:.2e}")


def launch_coop(fn, grid, block, args):
    params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    rc = lib.cuLaunchCooperativeKernel(
        fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, params
    )
    assert rc == 0, f"cuLaunchCooperativeKernel failed: {rc}"
    assert lib.cuCtxSynchronize() == 0


def quantize_q4_0_split(w: np.ndarray):
    M, K = w.shape
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32)
    amax = np.max(np.abs(blocks), axis=2)
    scale_f16 = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(0.0)).astype(np.float16)
    scale_eff = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
    q_signed = np.clip(np.rint(blocks * inv_scale[:, :, None]), -8, 7).astype(np.int16)
    q_u4 = (q_signed + 8).astype(np.uint8).reshape(M, nb, 16, 2)
    packed = (q_u4[:, :, :, 0] | (q_u4[:, :, :, 1] << 4)).astype(np.uint8)
    deq = (q_signed.astype(np.float32) * scale_eff[:, :, None]).reshape(M, K)
    return packed, scale_f16.view(np.uint16), deq


def test_hc_mix_mega():
    mega_path = os.path.join(KERNEL_DIR, "hyperconnection_mega.ptx")
    mega_ptx = open(mega_path, "rb").read() + b"\x00"
    mega_mod = ctypes.c_void_p()
    assert lib.cuModuleLoadData(ctypes.byref(mega_mod), mega_ptx) == 0
    fn_mega = ctypes.c_void_p()
    assert lib.cuModuleGetFunction(ctypes.byref(fn_mega), mega_mod, b"hc_mix_mega") == 0

    hc, hid, lr, eps = 4, 2048, 256, 1e-6
    hcd = hc * hid
    h = rng.standard_normal((hc, hid)).astype(np.float32)
    w_norm = (rng.standard_normal((hc, hid)) * 0.1).astype(np.float32)
    w_dn = (rng.standard_normal((lr, hcd)) * 0.02).astype(np.float32)
    w_up = (rng.standard_normal((hcd, lr)) * 0.02).astype(np.float32)
    w_inj = (rng.standard_normal((hc, hcd)) * 0.02).astype(np.float32)

    dn_wq, dn_ws, dn_deq = quantize_q4_0_split(w_dn)
    up_wq, up_ws, up_deq = quantize_q4_0_split(w_up)

    hnorm_ref = h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + eps) * (1.0 + w_norm)
    hnorm_flat = hnorm_ref.reshape(-1)
    lr_ref = silu((dn_deq @ hnorm_flat) / hc)
    up_ref = sigmoid((up_deq @ lr_ref).reshape(hc, hid))
    out_x_ref = np.mean(up_ref * hnorm_ref, axis=0)
    out_inj_ref = w_inj @ hnorm_flat

    dh = alloc_upload(h)
    dwn = alloc_upload(w_norm)
    ddwq, ddws = alloc_upload(dn_wq), alloc_upload(dn_ws)
    duwq, duws = alloc_upload(up_wq), alloc_upload(up_ws)
    dwinj = alloc_upload(w_inj)
    dhn = alloc_empty(h.nbytes)
    dxq = alloc_empty(hcd)
    dxm = alloc_empty((hcd // 32) * 8)
    dlr = alloc_empty(lr * 4)
    dox = alloc_empty(hid * 4)
    doinj = alloc_empty(hc * 4)
    dbar = alloc_upload(np.zeros(4, dtype=np.uint32))

    args = [
        dh, dwn, ddwq, ddws, duwq, duws, dwinj,
        dhn, dxq, dxm, dlr, dox, doinj, dbar,
        ctypes.c_uint32(hc), ctypes.c_uint32(hid), ctypes.c_uint32(lr), ctypes.c_float(eps)
    ]
    # Run TWICE back-to-back to verify persistent sense-reversing barrier across calls
    launch_coop(fn_mega, (82, 1, 1), (128, 1, 1), args)
    launch_coop(fn_mega, (82, 1, 1), (128, 1, 1), args)

    got_x = download(dox, (hid,))
    got_inj = download(doinj, (hc,))
    err_x = float(np.max(np.abs(got_x - out_x_ref)))
    err_inj = float(np.max(np.abs(got_inj - out_inj_ref)))
    free_dptr(dh, dwn, ddwq, ddws, duwq, duws, dwinj, dhn, dxq, dxm, dlr, dox, doinj, dbar)
    assert err_x < 0.05 and err_inj < 1e-4, f"hc_mix_mega err_x={err_x}, err_inj={err_inj}"
    print(f"  [PASS] hc_mix_mega (2x coop)  max_err_x={err_x:.2e}, max_err_inj={err_inj:.2e}")


def test_hc_fused_noncoop():
    gemv_path = os.path.join(KERNEL_DIR, "gemv_q4_0.ptx")
    gemv_ptx = open(gemv_path, "rb").read() + b"\x00"
    gemv_mod = ctypes.c_void_p()
    assert lib.cuModuleLoadData(ctypes.byref(gemv_mod), gemv_ptx) == 0
    fn_quant = ctypes.c_void_p()
    assert lib.cuModuleGetFunction(ctypes.byref(fn_quant), gemv_mod, b"quantize_q8_0") == 0

    hc, hid, lr = 4, 2048, 256
    hcd = hc * hid
    hnorm = rng.standard_normal((hc, hid)).astype(np.float32)
    w_dn = (rng.standard_normal((lr, hcd)) * 0.02).astype(np.float32)
    w_up = (rng.standard_normal((hcd, lr)) * 0.02).astype(np.float32)

    dn_wq, dn_ws, dn_deq = quantize_q4_0_split(w_dn)
    up_wq, up_ws, up_deq = quantize_q4_0_split(w_up)

    hnorm_flat = hnorm.reshape(-1)
    lr_ref = silu((dn_deq @ hnorm_flat) / hc)
    up_ref = sigmoid((up_deq @ lr_ref).reshape(hc, hid))
    out_x_ref = np.mean(up_ref * hnorm, axis=0)

    dhn = alloc_upload(hnorm)
    ddwq, ddws = alloc_upload(dn_wq), alloc_upload(dn_ws)
    duwq, duws = alloc_upload(up_wq), alloc_upload(up_ws)
    dxq = alloc_empty(hcd)
    dxm = alloc_empty((hcd // 32) * 8)
    dlr = alloc_empty(lr * 4)
    dox = alloc_empty(hid * 4)

    launch(fn_quant, (hcd // 32, 1, 1), (32, 1, 1), [dhn, dxq, dxm])
    launch(get_fn("hc_down_silu_dp4a"), ((lr + 3) // 4, 1, 1), (32, 4, 1),
           [ddwq, ddws, dxq, dxm, dlr, ctypes.c_uint32(lr), ctypes.c_uint32(hcd // 32), ctypes.c_float(1.0 / hc)])
    got_lr = download(dlr, (lr,))
    err_lr = float(np.max(np.abs(got_lr - lr_ref)))

    launch(fn_quant, (lr // 32, 1, 1), (32, 1, 1), [dlr, dxq, dxm])
    launch(get_fn("hc_up_mix_dp4a"), ((hid + 3) // 4, 1, 1), (32, 4, 1),
           [duwq, duws, dxq, dxm, dhn, dox, ctypes.c_uint32(hc), ctypes.c_uint32(hid), ctypes.c_uint32(lr // 32)])
    got_x = download(dox, (hid,))
    err_x = float(np.max(np.abs(got_x - out_x_ref)))

    free_dptr(dhn, ddwq, ddws, duwq, duws, dxq, dxm, dlr, dox)
    assert err_lr < 0.05 and err_x < 0.05, f"hc_fused err_lr={err_lr}, err_x={err_x}"
    print(f"  [PASS] hc_fused_noncoop       max_err_lr={err_lr:.2e}, max_err_x={err_x:.2e}")


def test_ple_gate_and_argmax():
    hc, hid = 4, 2048
    kn = rng.standard_normal((hc, hid)).astype(np.float32)
    qn = rng.standard_normal((hc, hid)).astype(np.float32)
    val = rng.standard_normal(hid).astype(np.float32)
    dots = np.sum(kn * qn, axis=-1, keepdims=True) / math.sqrt(hid)
    g = np.sqrt(np.maximum(np.abs(dots), 1e-6)) * np.sign(dots)
    ref = sigmoid(g) * val[None, :]
    dkn, dqn, dv, do = alloc_upload(kn), alloc_upload(qn), alloc_upload(val), alloc_empty(kn.nbytes)
    launch(get_fn("ple_gate_step"), (hc, 1, 1), (256, 1, 1), [dkn, dqn, dv, do, ctypes.c_uint32(hid)])
    got = download(do, (hc, hid))
    err = float(np.max(np.abs(got - ref)))
    free_dptr(dkn, dqn, dv, do)
    assert err < 1e-4, f"ple_gate_step err={err}"
    print(f"  [PASS] ple_gate_step          max_err={err:.2e}")

    vocab = 248320
    logits = rng.standard_normal(vocab).astype(np.float32)
    logits[123456] = 42.5
    dl, di = alloc_upload(logits), alloc_empty(4)
    launch(get_fn("argmax_f32"), (1, 1, 1), (256, 1, 1), [dl, di, ctypes.c_uint32(vocab)])
    got_id = int(download(di, (1,), dtype=np.uint32)[0])
    free_dptr(dl, di)
    assert got_id == 123456, f"argmax got {got_id}"
    print(f"  [PASS] argmax_f32             exact match (id={got_id} / {vocab})")


def apply_partial_rope_np(x: np.ndarray, pos: int, rdim: int, theta: float) -> np.ndarray:
    out = x.copy()
    rhalf = rdim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, rdim, 2, dtype=np.float32) / rdim))
    ang = np.float32(pos) * inv_freq
    cs, sn = np.cos(ang), np.sin(ang)
    x0, x1 = x[..., :rhalf], x[..., rhalf:rdim]
    out[..., :rhalf] = x0 * cs - x1 * sn
    out[..., rhalf:rdim] = x1 * cs + x0 * sn
    return out


def rmsnorm_zc_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv_rms * (1.0 + w)


def test_rope_qnorm_and_gqa_q4_dense():
    nh, nkvh, hd, rdim, seq = 16, 2, 256, 64, 17
    nb = hd // 32
    theta, eps = 10000000.0, 1e-6
    qnorm_w = (rng.standard_normal(hd) * 0.1).astype(np.float32)

    kqc_buf = np.zeros((seq, nkvh, nb, 16), dtype=np.uint8)
    ksc_buf = np.zeros((seq, nkvh, nb), dtype=np.uint16)
    vqc_buf = np.zeros((seq, nkvh, nb, 16), dtype=np.uint8)
    vsc_buf = np.zeros((seq, nkvh, nb), dtype=np.uint16)

    dkqc = alloc_upload(kqc_buf)
    dksc = alloc_upload(ksc_buf)
    dvqc = alloc_upload(vqc_buf)
    dvsc = alloc_upload(vsc_buf)
    dqw = alloc_upload(qnorm_w)
    dqo = alloc_empty(nh * hd * 4)
    dgo = alloc_empty(nh * hd * 4)
    dpos = alloc_empty(4)
    do = alloc_empty(nh * hd * 4)

    kdeq_all = np.zeros((seq, nkvh, hd), dtype=np.float32)
    vdeq_all = np.zeros((seq, nkvh, hd), dtype=np.float32)
    krot_all = np.zeros((seq, nkvh, hd), dtype=np.float32)
    vfp_all = np.zeros((seq, nkvh, hd), dtype=np.float32)

    fn_rq = get_fn("rope_qnorm_kv_write_q4")
    fn_gqa = get_fn("gqa_attention_q4_sparse")

    last_q_ref = None
    last_g_ref = None
    max_q_err = 0.0
    for pos in range(seq):
        qg = rng.standard_normal((nh, 2 * hd)).astype(np.float32)
        k = rng.standard_normal((nkvh, hd)).astype(np.float32)
        v = rng.standard_normal((nkvh, hd)).astype(np.float32)

        q_raw, g_ref = qg[:, :hd], qg[:, hd:]
        q_ref = apply_partial_rope_np(rmsnorm_zc_np(q_raw, qnorm_w, eps), pos, rdim, theta)
        k_rot = apply_partial_rope_np(k, pos, rdim, theta)
        _, _, k_deq = quantize_q4_0_split(k_rot)
        _, _, v_deq = quantize_q4_0_split(v)
        kdeq_all[pos] = k_deq
        vdeq_all[pos] = v_deq
        krot_all[pos] = k_rot
        vfp_all[pos] = v
        last_q_ref, last_g_ref = q_ref, g_ref

        dqg, dk, dv = alloc_upload(qg), alloc_upload(k), alloc_upload(v)
        lib.cuMemcpyHtoD_v2(dpos, ctypes.byref(ctypes.c_uint32(pos)), 4)
        args = [
            dqg, dqw, dk, dv, dkqc, dksc, dvqc, dvsc, dqo, dgo, dpos,
            ctypes.c_uint32(nh), ctypes.c_uint32(nkvh), ctypes.c_uint32(hd),
            ctypes.c_uint32(rdim), ctypes.c_float(theta), ctypes.c_float(eps),
        ]
        if pos == 0:
            # Equal T/H/W coordinates exercise long text positions in a single KV slot.
            x = rmsnorm_zc_np(q_raw.astype(np.float64), qnorm_w.astype(np.float64), eps)
            half = rdim // 2
            pairs = x[:, :half] + 1j * x[:, half:rdim]
            freq = theta ** (-np.arange(half, dtype=np.float64) / half)
            for coord in (100000, 105831, 115708, 524287):
                table = alloc_upload(np.full(3, coord, dtype=np.uint32))
                launch(fn_rq, (nh, 1, 1), (256, 1, 1), args + [table])
                rotated = download(dqo, (nh, hd))
                free_dptr(table)
                actual = rotated[:, :half] + 1j * rotated[:, half:rdim]
                expected = pairs * np.exp(1j * coord * freq)
                err = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                assert err < 1e-6, f"RoPE position {coord}: relative error {err}"
                print(f"  [PASS] RoPE position={coord} relative error={err:.2e}")
        launch(fn_rq, (nh, 1, 1), (256, 1, 1), args + [ctypes.c_uint64(0)])
        got_q = download(dqo, (nh, hd))
        max_q_err = max(max_q_err, float(np.max(np.abs(got_q - q_ref))))
        free_dptr(dqg, dk, dv)

    # Dense GQA over Q4_0 KV cache at pos = seq - 1
    ref = np.zeros((nh, hd), dtype=np.float32)
    for h in range(nh):
        kvh = h // (nh // nkvh)
        scores = (kdeq_all[:, kvh, :] @ last_q_ref[h]) / math.sqrt(hd)
        w = np.exp(scores - np.max(scores))
        w /= np.sum(w)
        ref[h] = (w @ vdeq_all[:, kvh, :]) * sigmoid(last_g_ref[h])

    launch(fn_gqa, (nkvh, 1, 1), (32, 8, 1), [
        dqo, dgo, dkqc, dksc, dvqc, dvsc, ctypes.c_uint64(0), do, dpos,
        ctypes.c_uint32(nh), ctypes.c_uint32(nkvh), ctypes.c_uint32(hd), ctypes.c_uint32(512),
    ])
    got = download(do, (nh, hd))
    got_kq = download(dkqc, (seq, nkvh, nb, 16), dtype=np.uint8)
    got_ks = download(dksc, (seq, nkvh, nb), dtype=np.float16).astype(np.float32)
    got_vq = download(dvqc, (seq, nkvh, nb, 16), dtype=np.uint8)
    got_vs = download(dvsc, (seq, nkvh, nb), dtype=np.float16).astype(np.float32)
    free_dptr(dkqc, dksc, dvqc, dvsc, dqw, dqo, dgo, dpos, do)

    def dequant_gpu(q_u8, s_f32):
        lo = (q_u8 & 0x0F).astype(np.int16) - 8
        hi = (q_u8 >> 4).astype(np.int16) - 8
        vals = np.stack([lo, hi], axis=-1).reshape(seq, nkvh, nb, 32).astype(np.float32)
        return (vals * s_f32[..., None]).reshape(seq, nkvh, hd)

    gpu_k = dequant_gpu(got_kq, got_ks)
    gpu_v = dequant_gpu(got_vq, got_vs)
    ks_exp = np.repeat(got_ks, 32, axis=-1)
    max_qtz_err = float(np.max(np.abs(gpu_k - krot_all) - 0.51 * ks_exp))
    err_v_tie = float(np.max(np.abs(gpu_v - vdeq_all)))
    assert max_qtz_err < 1e-4 and err_v_tie < 1e-5, (
        f"Q4 KV write out of Q4_0 bound: excess={max_qtz_err}, err_v_tie={err_v_tie}"
    )

    ref_exact_kv = np.zeros((nh, hd), dtype=np.float32)
    for h in range(nh):
        kvh = h // (nh // nkvh)
        scores = (gpu_k[:, kvh, :] @ last_q_ref[h]) / math.sqrt(hd)
        w = np.exp(scores - np.max(scores))
        w /= np.sum(w)
        ref_exact_kv[h] = (w @ gpu_v[:, kvh, :]) * sigmoid(last_g_ref[h])

    err_gqa = float(np.max(np.abs(got - ref_exact_kv)))
    assert max_q_err < 1e-4 and err_gqa < 1e-5, f"q_err={max_q_err}, gqa_q4_err={err_gqa}"
    print(f"  [PASS] rope_qnorm_kv_write_q4 max_q_err={max_q_err:.2e}, gqa_q4_dense_err={err_gqa:.2e}")


def test_qsa_indexer_prep():
    idx_nh, idx_hd, rdim = 4, 128, 64
    theta, eps = 10000000.0, 1e-6
    qln = (rng.standard_normal(idx_hd) * 0.1).astype(np.float32)
    kln = (rng.standard_normal(idx_hd) * 0.1).astype(np.float32)
    qks = rng.standard_normal((8, idx_nh + 1, idx_hd)).astype(np.float32)

    dqln, dkln = alloc_upload(qln), alloc_upload(kln)
    dqo = alloc_empty(idx_nh * idx_hd * 4)
    dtail = alloc_upload(np.zeros(idx_hd, dtype=np.float32))
    dkc = alloc_empty(2 * idx_hd * 2)
    dpos = alloc_empty(4)
    fn_prep = get_fn("qsa_indexer_prep")

    for pos in range(8):
        dqk = alloc_upload(qks[pos])
        lib.cuMemcpyHtoD_v2(dpos, ctypes.byref(ctypes.c_uint32(pos)), 4)
        launch(fn_prep, (1, 1, 1), (128, 1, 1), [
            dqk, dqln, dkln, dqo, dtail, dkc, dpos,
            ctypes.c_uint32(idx_nh), ctypes.c_uint32(idx_hd),
            ctypes.c_uint32(rdim), ctypes.c_float(theta), ctypes.c_float(eps),
            ctypes.c_uint64(0),
        ])
        free_dptr(dqk)

    got_q = download(dqo, (idx_nh, idx_hd))
    got_kc = download(dkc, (2, idx_hd), dtype=np.float16).astype(np.float32)

    ref_q = apply_partial_rope_np(rmsnorm_zc_np(qks[7, :idx_nh], qln, eps), 7, rdim, theta)
    ref_kc = np.zeros((2, idx_hd), dtype=np.float32)
    for g in range(2):
        k_mean = np.mean(qks[g * 4 : (g + 1) * 4, idx_nh], axis=0)
        ref_kc[g] = apply_partial_rope_np(rmsnorm_zc_np(k_mean, kln, eps), g * 4, rdim, theta).astype(np.float16).astype(np.float32)

    err_q = float(np.max(np.abs(got_q - ref_q)))
    err_k = float(np.max(np.abs(got_kc - ref_kc)))
    free_dptr(dqln, dkln, dqo, dtail, dkc, dpos)
    assert err_q < 1e-4 and err_k < 2e-3, f"qsa_prep err_q={err_q}, err_k={err_k}"
    print(f"  [PASS] qsa_indexer_prep       err_q={err_q:.2e}, err_k={err_k:.2e}")


def test_qsa_score_and_topk():
    idx_nh, idx_hd, gbudget = 4, 128, 512
    fn_score = get_fn("qsa_score_groups")
    fn_topk = get_fn("qsa_topk_groups")

    for n_groups in (1000, 131072):
        pos = n_groups * 4 - 1
        idx_q = rng.standard_normal((idx_nh, idx_hd)).astype(np.float32)
        k_cache = (rng.standard_normal((n_groups, idx_hd)) * 0.2).astype(np.float16)
        if n_groups == 1000:
            # Force exact duplicate key blocks around boundary to stress tie-breaking
            k_cache[10:25] = k_cache[10]

        dq = alloc_upload(idx_q)
        dkc = alloc_upload(k_cache)
        dsc = alloc_empty(n_groups * 4)
        dtop = alloc_empty(gbudget * 4)
        dpos = alloc_upload(np.array([pos], dtype=np.uint32))

        launch(fn_score, (256, 1, 1), (256, 1, 1), [
            dq, dkc, dsc, dpos, ctypes.c_uint32(idx_nh), ctypes.c_uint32(idx_hd), ctypes.c_uint32(gbudget)
        ])
        launch(fn_topk, (1, 1, 1), (256, 1, 1), [dsc, dtop, dpos, ctypes.c_uint32(gbudget)])

        got_sc = download(dsc, (n_groups,))
        got_top = download(dtop, (gbudget,), dtype=np.uint32)
        free_dptr(dq, dkc, dsc, dtop, dpos)

        dots = idx_q @ k_cache.astype(np.float32).T
        ref_sc = np.sum(np.maximum(dots, 0.0), axis=0) / math.sqrt(idx_hd)
        err_sc = float(np.max(np.abs(got_sc - ref_sc)))
        assert err_sc < 1e-4, f"qsa_score_groups({n_groups}) err={err_sc}"

        assert len(np.unique(got_top)) == gbudget, "Duplicate indices in topk output!"
        ref_top_vals = np.sort(got_sc)[-gbudget:]
        got_top_vals = np.sort(got_sc[got_top])
        assert np.array_equal(got_top_vals, ref_top_vals), f"Top-{gbudget} mismatch at n_groups={n_groups}"
        print(f"  [PASS] qsa_score+topk({n_groups}) err_sc={err_sc:.2e}, exact top-{gbudget} match")


def test_gqa_q4_sparse_mode():
    nh, nkvh, hd, gbudget = 16, 2, 256, 512
    seq = 2203  # n_complete_groups=550 > 512, tail=3
    ngrp = seq >> 2
    q = rng.standard_normal((nh, hd)).astype(np.float32)
    gate = rng.standard_normal((nh, hd)).astype(np.float32)
    k_fp = rng.standard_normal((seq, nkvh, hd)).astype(np.float32)
    v_fp = rng.standard_normal((seq, nkvh, hd)).astype(np.float32)
    kq, ks, kdeq = quantize_q4_0_split(k_fp.reshape(seq * nkvh, hd))
    vq, vs, vdeq = quantize_q4_0_split(v_fp.reshape(seq * nkvh, hd))
    kdeq = kdeq.reshape(seq, nkvh, hd)
    vdeq = vdeq.reshape(seq, nkvh, hd)

    topk_groups = rng.choice(ngrp, size=gbudget, replace=False).astype(np.uint32)
    sel_tokens = np.concatenate([
        (topk_groups[:, None] * 4 + np.arange(4, dtype=np.uint32)[None, :]).reshape(-1),
        np.arange(ngrp * 4, seq, dtype=np.uint32),
    ])

    ref = np.zeros((nh, hd), dtype=np.float32)
    for h in range(nh):
        kvh = h // (nh // nkvh)
        scores = (kdeq[sel_tokens, kvh, :] @ q[h]) / math.sqrt(hd)
        w = np.exp(scores - np.max(scores))
        w /= np.sum(w)
        ref[h] = (w @ vdeq[sel_tokens, kvh, :]) * sigmoid(gate[h])

    dq, dg = alloc_upload(q), alloc_upload(gate)
    dkq, dks = alloc_upload(kq), alloc_upload(ks)
    dvq, dvs = alloc_upload(vq), alloc_upload(vs)
    dtop = alloc_upload(topk_groups)
    dpos = alloc_upload(np.array([seq - 1], dtype=np.uint32))
    do = alloc_empty(q.nbytes)

    launch(get_fn("gqa_attention_q4_sparse"), (nkvh, 1, 1), (32, 8, 1), [
        dq, dg, dkq, dks, dvq, dvs, dtop, do, dpos,
        ctypes.c_uint32(nh), ctypes.c_uint32(nkvh), ctypes.c_uint32(hd), ctypes.c_uint32(gbudget),
    ])
    got = download(do, (nh, hd))
    err = float(np.max(np.abs(got - ref)))
    free_dptr(dq, dg, dkq, dks, dvq, dvs, dtop, dpos, do)
    assert err < 1e-4, f"gqa_attention_q4_sparse(sparse) err={err}"
    print(f"  [PASS] gqa_q4_sparse (seq={seq}) max_err={err:.2e}")


def test_gqa_q4_splitk():
    nh, nkvh, hd, seq, gbudget, nsplits = 16, 2, 256, 8500, 2048, 32
    rng = np.random.default_rng(7)
    q = rng.standard_normal((nh, hd)).astype(np.float32)
    gate = rng.standard_normal((nh, hd)).astype(np.float32)
    k_fp = rng.standard_normal((seq, nkvh, hd)).astype(np.float32)
    v_fp = rng.standard_normal((seq, nkvh, hd)).astype(np.float32)
    kq, ks, kdeq = quantize_q4_0_split(k_fp.reshape(seq * nkvh, hd))
    vq, vs, vdeq = quantize_q4_0_split(v_fp.reshape(seq * nkvh, hd))
    kdeq = kdeq.reshape(seq, nkvh, hd)
    vdeq = vdeq.reshape(seq, nkvh, hd)

    ng = seq >> 2
    topk_groups = rng.choice(ng, size=gbudget, replace=False).astype(np.uint32)
    sel = np.concatenate([
        (topk_groups[:, None] * 4 + np.arange(4, dtype=np.uint32)[None, :]).reshape(-1),
        np.arange(ng * 4, seq, dtype=np.uint32),
    ])

    ref = np.zeros((nh, hd), dtype=np.float32)
    for h in range(nh):
        kvh = h // (nh // nkvh)
        sc = (kdeq[sel, kvh, :] @ q[h]) / math.sqrt(hd)
        w = np.exp(sc - np.max(sc))
        w /= np.sum(w)
        ref[h] = (w @ vdeq[sel, kvh, :]) * sigmoid(gate[h])

    dq, dg = alloc_upload(q), alloc_upload(gate)
    dkq, dks = alloc_upload(kq), alloc_upload(ks)
    dvq, dvs = alloc_upload(vq), alloc_upload(vs)
    dtop = alloc_upload(topk_groups)
    dpos = alloc_upload(np.array([seq - 1], dtype=np.uint32))
    dpo = alloc_empty(nsplits * nh * hd * 4)
    dpml = alloc_empty(nsplits * nh * 2 * 4)
    do = alloc_empty(q.nbytes)

    launch(get_fn("gqa_q4_sparse_splitk"), (nkvh, nsplits, 1), (32, 8, 1), [
        dq, dkq, dks, dvq, dvs, dtop, dpo, dpml, dpos,
        ctypes.c_uint32(nh), ctypes.c_uint32(nkvh), ctypes.c_uint32(hd),
        ctypes.c_uint32(gbudget), ctypes.c_uint32(nsplits),
    ])
    launch(get_fn("gqa_q4_splitk_reduce"), (nh, 1, 1), (256, 1, 1), [
        dpo, dpml, dg, do,
        ctypes.c_uint32(nh), ctypes.c_uint32(hd), ctypes.c_uint32(nsplits),
    ])
    got = download(do, (nh, hd))
    free_dptr(dq, dg, dkq, dks, dvq, dvs, dtop, dpos, dpo, dpml, do)
    err = float(np.max(np.abs(got - ref)))
    assert err < 1e-4, f"gqa_q4_sparse_splitk err={err}"
    print(f"  [PASS] gqa_q4_splitk (seq={seq}, gb={gbudget}, K={nsplits}) max_err={err:.2e}")


if __name__ == "__main__":
    print("=== Running Qwen4 sm_86 PTX Kernel Unit Tests on RTX 3090 ===")
    test_rmsnorm_zero_centered()
    test_rmsnorm_gated_sigmoid()
    test_conv1d_silu_step()
    test_deltanet_step()
    test_moe_router_topk()
    test_gqa_attention_gated()
    test_hc_mix_mega()
    test_hc_fused_noncoop()
    test_ple_gate_and_argmax()
    test_rope_qnorm_and_gqa_q4_dense()
    test_qsa_indexer_prep()
    test_qsa_score_and_topk()
    test_gqa_q4_sparse_mode()
    test_gqa_q4_splitk()
    print("=== ALL QWEN4 PTX KERNEL UNIT TESTS PASSED! ===")
