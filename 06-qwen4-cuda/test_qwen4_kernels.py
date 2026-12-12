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

ptx_path = os.path.join(os.path.dirname(__file__), "kernels", "qwen4_kernels.ptx")
ptx = open(ptx_path, "rb").read() + b"\x00"
mod = ctypes.c_void_p()
assert lib.cuModuleLoadData(ctypes.byref(mod), ptx) == 0


def get_fn(name: str):
    fn = ctypes.c_void_p()
    assert lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()) == 0
    return fn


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


if __name__ == "__main__":
    print("=== Running Qwen4 sm_86 PTX Kernel Unit Tests on RTX 3090 ===")
    test_rmsnorm_zero_centered()
    test_rmsnorm_gated_sigmoid()
    test_conv1d_silu_step()
    test_deltanet_step()
    test_moe_router_topk()
    test_gqa_attention_gated()
    test_ple_gate_and_argmax()
    print("=== ALL QWEN4 PTX KERNEL UNIT TESTS PASSED! ===")
