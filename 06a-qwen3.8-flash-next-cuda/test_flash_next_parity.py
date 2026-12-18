#!/usr/bin/env python3
"""
test_flash_next_parity.py — Numerical unit tests & end-to-end GPU parity
for Qwen3.8-Flash-Next (512 experts, top-10, 24-head GQA grp_sz=12, 48-head DeltaNet, D=2560).
"""

import ctypes
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
KERNEL_DIR = os.path.normpath(os.path.join(THIS_DIR, "..", "shared", "cuda", "kernels"))
SCRIPTS_DIR = os.path.normpath(os.path.join(THIS_DIR, "..", "scripts"))
SHARED_CUDA = os.path.normpath(os.path.join(THIS_DIR, "..", "shared", "cuda"))

sys.path.insert(0, SHARED_CUDA)
from export_hybrid_moe import export_synthetic, quantize_q4_0_split  # noqa: E402

lib = ctypes.CDLL("libcuda.so.1")
assert lib.cuInit(0) == 0
dev = ctypes.c_int()
assert lib.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0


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
        if p and p.value:
            assert lib.cuMemFree_v2(p) == 0


def launch(fn, grid, block, args):
    params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    rc = lib.cuLaunchKernel(
        fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, params, None
    )
    assert rc == 0, f"cuLaunchKernel failed: {rc}"
    assert lib.cuCtxSynchronize() == 0


def quant_q4_ref(w: np.ndarray):
    wq_b, ws_b = quantize_q4_0_split(w)
    orig = w.shape
    K = orig[-1]
    M = int(np.prod(orig[:-1]))
    nb = K // 32
    wq = np.frombuffer(wq_b, dtype=np.uint8).reshape(orig[:-1] + (K // 2,))
    ws = np.frombuffer(ws_b, dtype="<u2").reshape(orig[:-1] + (nb,))
    q_lo = (wq.reshape(M, nb, 16) & 0xF).astype(np.int16) - 8
    q_hi = (wq.reshape(M, nb, 16) >> 4).astype(np.int16) - 8
    q_signed = np.stack([q_lo, q_hi], axis=-1).reshape(M, nb, 32)
    scale_eff = ws.view(np.float16).astype(np.float32).reshape(M, nb, 1)
    deq = (q_signed.astype(np.float32) * scale_eff).reshape(orig)
    return wq, ws, deq


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


mod_gemv = load_mod("gemv_q4_0.ptx")
mod_tc = load_mod("gemm_q4_0_tc.ptx")
mod_hc = load_mod("hyperconnection.ptx")
mod_dn = load_mod("deltanet.ptx")
mod_attn = load_mod("rotary.ptx", "attention.ptx")
mod_moe = load_mod("moe.ptx")
rng = np.random.default_rng(2027)


def test_q2_expert_expansion():
    # Probe both ends of each plane, including the last expert and negative scales.
    blocks = 25600
    plane = blocks * 512
    ids = np.array([511, 0], dtype=np.uint32)
    src = alloc_empty(3 * plane * 18)
    dst = alloc_empty(3 * plane * 32)
    scales = alloc_empty(3 * plane * 4)
    selected = alloc_upload(ids)
    tasks = alloc_upload(np.array([[3, 0, 0, 0], [0, 0, 33, 0], [0, 32, 33, 0],
                                   [511, 33, 34, 0]], dtype=np.uint32))
    kernel = get_fn(mod_moe, "expand_q2_experts")
    try:
        null = ctypes.c_uint64(0)
        random = np.random.default_rng(42)
        for expert in ids.tolist():
            for proj in range(3):
                raw = random.integers(0, 256, (blocks, 18), dtype=np.uint8)
                raw[:, :2] = random.uniform(-0.1, 0.1, blocks).astype("<f2").view(np.uint8).reshape(-1, 2)
                ptr = ctypes.c_uint64(src.value + (proj * 512 + expert) * blocks * 18)
                assert lib.cuMemcpyHtoD_v2(ptr, raw.ctypes.data_as(ctypes.c_void_p), raw.nbytes) == 0
        for index, table, count in ((selected, null, len(ids)), (null, tasks, 4), (null, null, 512)):
            assert lib.cuMemsetD8_v2(dst, 0, 3 * plane * 32) == 0
            assert lib.cuMemsetD8_v2(scales, 0, 3 * plane * 4) == 0
            launch(kernel, (400, count * 3, 1), (256, 1, 1), [src, index, dst, scales, table])
            for expert in ids.tolist():
                for proj in range(3):
                    row = 2 * expert + proj if proj < 2 else 1024 + expert
                    for block in (0, blocks - 1):
                        i = (proj * 512 + expert) * blocks + block
                        j = row * blocks + block
                        raw = download(ctypes.c_uint64(src.value + i * 18), 18, np.uint8)
                        codes = ((raw[2:, None] >> np.arange(0, 8, 2)) & 3).flatten() + 7
                        expected = codes[::2] | (codes[1::2] << 4)
                        got = download(ctypes.c_uint64(dst.value + j * 32), 32, np.uint8)
                        scale = download(ctypes.c_uint64(scales.value + j * 4), 4, np.uint8)
                        np.testing.assert_array_equal(got, expected)
                        np.testing.assert_array_equal(scale, np.tile(raw[:2], 2))
        # Compare direct GGUF reads against the expanded Q4 reference, bit for bit.
        xq = alloc_upload(random.integers(-127, 128, 2560, dtype=np.int8))
        meta = alloc_upload(random.uniform(-0.1, 0.1, 160).astype(np.float32))
        weights = alloc_upload(np.array([0.25, 0.75], np.float32))
        out = alloc_empty(2560 * 4)
        try:
            for down in (False, True):
                values = []
                offset = 2 * plane if down else 0
                for data, scale in [(ctypes.c_uint64(dst.value + offset * 32),
                                     ctypes.c_uint64(scales.value + offset * 4)),
                                    (ctypes.c_uint64(src.value + offset * 18), null)]:
                    args = [data, scale, xq, meta, selected]
                    if down:
                        args.extend([weights, out, ctypes.c_uint32(2), ctypes.c_uint32(2560), ctypes.c_uint32(20)])
                        name, grid, size = "gemv_q4_0_moe_down_dp4a", (640, 1, 1), 2560
                    else:
                        args.extend([out, ctypes.c_uint32(640), ctypes.c_uint32(80)])
                        name, grid, size = "gemv_q4_0_moe_gate_up_dp4a", (160, 2, 1), 1280
                    launch(get_fn(mod_moe, name), grid, (32, 4, 1), args)
                    values.append(download(out, size, np.uint32))
                np.testing.assert_array_equal(*values)
        finally:
            free_dptr(xq, meta, weights, out)
    finally:
        free_dptr(src, dst, scales, selected, tasks)
    print("  [PASS] Q2_0 gate/up/down codes and signed scales (selected, bucketed and full)")


def test_decode_sparse_selection():
    random = np.random.default_rng(23)
    kernel = get_fn(mod_attn, "qsa_topk_groups")
    for groups, budget in [(513, 512), (24576, 512), (131072, 1024)]:
        for scores in (random.permutation(groups).astype(np.float32),
                       random.integers(0, 8, groups).astype(np.float32)):
            src = alloc_upload(scores)
            pos = alloc_upload(np.array([4 * groups - 1], np.uint32))
            dst = alloc_empty(4 * budget)
            try:
                for threads in (256, 1024):
                    launch(kernel, (1, 1, 1), (threads, 1, 1),
                           [src, dst, pos, ctypes.c_uint32(budget)])
                    ids = download(dst, budget, np.uint32)
                    assert len(np.unique(ids)) == budget
                    np.testing.assert_array_equal(np.sort(scores[ids]), np.sort(scores)[-budget:])
            finally:
                free_dptr(src, pos, dst)


def test_moe_router_512_top10():
    nexp, topk = 512, 10
    # Single-token router: include high logits in 256..511 to force upper-half selection
    logits = rng.standard_normal(nexp).astype(np.float32)
    logits[400:415] += 4.5
    p = np.exp(logits - np.max(logits))
    p /= np.sum(p)
    ref_ids = np.argsort(-p, kind="stable")[:topk].astype(np.uint32)
    ref_w = p[ref_ids]
    ref_w /= np.sum(ref_w)

    dl = alloc_upload(logits)
    di = alloc_empty(topk * 4)
    dw = alloc_empty(topk * 4)
    launch(get_fn(mod_moe, "moe_router_topk"), (1, 1, 1), (256, 1, 1), [
        dl, di, dw, ctypes.c_uint32(nexp), ctypes.c_uint32(topk)
    ])
    got_ids = download(di, topk, dtype=np.uint32)
    got_w = download(dw, topk)
    free_dptr(dl, di, dw)
    assert np.array_equal(got_ids, ref_ids), f"decode router ids {got_ids} != {ref_ids}"
    assert np.any(got_ids >= 256)
    err_w = float(np.max(np.abs(got_w - ref_w)))
    assert err_w < 1e-6, f"decode router w err={err_w}"
    print(f"  [PASS] moe_router_topk (512E top-10) max_err_w={err_w:.2e}")

    # Batched router (B=37) + tie breaking in 256..511
    B = 37
    blog = rng.standard_normal((B, nexp)).astype(np.float32)
    blog[:, 300:312] += 4.0
    blog[0] = -10.0
    blog[0, [500, 300, 10, 400, 260, 511, 255, 256, 128, 350, 450]] = 5.0
    dl = alloc_upload(blog)
    di = alloc_empty(B * topk * 4)
    dw = alloc_empty(B * topk * 4)
    launch(get_fn(mod_moe, "moe_router_topk_batched"), (B, 1, 1), (256, 1, 1), [
        dl, di, dw, ctypes.c_uint32(nexp), ctypes.c_uint32(topk)
    ])
    g_ids = download(di, (B, topk), dtype=np.uint32)
    g_w = download(dw, (B, topk))
    free_dptr(dl, di, dw)
    max_w_err = 0.0
    for b in range(B):
        bp = np.exp(blog[b] - np.max(blog[b]))
        bp /= np.sum(bp)
        r_ids = np.argsort(-bp, kind="stable")[:topk].astype(np.uint32)
        r_w = bp[r_ids]
        r_w /= np.sum(r_w)
        assert np.array_equal(g_ids[b], r_ids), f"b={b}: {g_ids[b]} != {r_ids}"
        max_w_err = max(max_w_err, float(np.max(np.abs(g_w[b] - r_w))))
    assert max_w_err < 1e-6
    print(f"  [PASS] moe_router_topk_batched (B={B}, 512E top-10 + ties) max_err_w={max_w_err:.2e}")


def test_moe_512_top10_decode_and_prefill():
    cases = [
        # 1. Full 512 experts + top-10 (hits expert IDs 256..511; ~71 MB VRAM)
        (512, 10, 512, 160, np.array([3, 127, 255, 256, 301, 389, 412, 460, 499, 511], dtype=np.uint32)),
        # 2. Exact Flash-Next hidden=2560, moe_inter=640, top-10 (nb=20; ~177 MB VRAM)
        (64, 10, 2560, 640, np.array([1, 7, 13, 19, 25, 31, 38, 44, 52, 63], dtype=np.uint32)),
    ]
    for nexp, topk, hid, inter, ids in cases:
        x = rng.standard_normal(hid).astype(np.float32) * 0.3
        w_exp = np.linspace(0.05, 0.15, topk, dtype=np.float32)
        w_exp /= np.sum(w_exp)

        gu_f32 = np.zeros((nexp, 2 * inter, hid), dtype=np.float32)
        dn_f32 = np.zeros((nexp, hid, inter), dtype=np.float32)
        for e in ids:
            gu_f32[e] = rng.standard_normal((2 * inter, hid)).astype(np.float32) * 0.05
            dn_f32[e] = rng.standard_normal((hid, inter)).astype(np.float32) * 0.05
        gu_wq, gu_ws, gu_deq = quant_q4_ref(gu_f32)
        dn_wq, dn_ws, dn_deq = quant_q4_ref(dn_f32)

        ref_y = np.zeros(hid, dtype=np.float32)
        for k_i, eid in enumerate(ids):
            gu_out = gu_deq[eid] @ x
            act = silu(gu_out[:inter]) * gu_out[inter:]
            ref_y += (dn_deq[eid] @ act) * w_exp[k_i]

        dx = alloc_upload(x)
        dxq = alloc_empty(hid)
        dxm = alloc_empty((hid // 32) * 8)
        dguq, dgus = alloc_upload(gu_wq), alloc_upload(gu_ws)
        ddnq, ddns = alloc_upload(dn_wq), alloc_upload(dn_ws)
        dids = alloc_upload(ids)
        dew = alloc_upload(w_exp)
        dact = alloc_empty(topk * inter * 4)
        dmq = alloc_empty(topk * inter)
        dmm = alloc_empty((topk * inter // 32) * 8)
        dy = alloc_empty(hid * 4)

        launch(get_fn(mod_gemv, "quantize_q8_0"), (hid // 32, 1, 1), (32, 1, 1), [dx, dxq, dxm])
        launch(get_fn(mod_moe, "gemv_q4_0_moe_gate_up_dp4a"), ((inter + 3) // 4, topk, 1), (32, 4, 1), [
            dguq, dgus, dxq, dxm, dids, dact, ctypes.c_uint32(inter), ctypes.c_uint32(hid // 32)
        ])
        launch(get_fn(mod_gemv, "quantize_q8_0"), (topk * inter // 32, 1, 1), (32, 1, 1), [dact, dmq, dmm])
        launch(get_fn(mod_moe, "gemv_q4_0_moe_down_dp4a"), ((hid + 3) // 4, 1, 1), (32, 4, 1), [
            ddnq, ddns, dmq, dmm, dids, dew, dy, ctypes.c_uint32(topk), ctypes.c_uint32(hid), ctypes.c_uint32(inter // 32)
        ])
        got_y = download(dy, hid)
        free_dptr(dx, dxq, dxm, dids, dew, dact, dmq, dmm, dy)
        cos = float(np.dot(got_y, ref_y) / (np.linalg.norm(got_y) * np.linalg.norm(ref_y) + 1e-12))
        err = float(np.max(np.abs(got_y - ref_y)))
        assert cos > 0.999 and err < 0.05, f"decode MoE ({nexp}E, D={hid}, I={inter}) cos={cos}, err={err}"
        print(f"  [PASS] moe_dp4a ({nexp}E top-{topk}, D={hid}, I={inter}) max_err={err:.2e}, cos={cos:.6f}")

        B = 129
        bx = rng.standard_normal((B, hid)).astype(np.float32) * 0.25
        bids = np.stack([np.roll(ids, b % topk) for b in range(B)]).astype(np.uint32)
        bw = np.tile(w_exp, (B, 1)).astype(np.float32)

        ref_by = np.zeros((B, hid), dtype=np.float32)
        for b in range(B):
            for k_i in range(topk):
                eid = int(bids[b, k_i])
                gu_out = gu_deq[eid] @ bx[b]
                act = silu(gu_out[:inter]) * gu_out[inter:]
                ref_by[b] += (dn_deq[eid] @ act) * bw[b, k_i]

        ntot = B * topk
        max_tasks = nexp + (ntot // 32) + 16
        pitch_b = (B + 31) & ~31
        pitch_tot = (ntot + 31) & ~31

        dbx = alloc_upload(bx)
        dbxq = alloc_empty(pitch_b * hid)
        dbxm = alloc_empty(pitch_b * (hid // 32) * 8)
        dbids, dbw = alloc_upload(bids), alloc_upload(bw)
        dtasks = alloc_empty(max_tasks * 16)
        dtok = alloc_empty(ntot * 4)
        dorig = alloc_empty(ntot * 4)
        dsw = alloc_empty(ntot * 4)
        dmact = alloc_empty(ntot * inter * 4)
        dmxq = alloc_empty(pitch_tot * inter)
        dmxm = alloc_empty(pitch_tot * (inter // 32) * 8)
        dpart = alloc_empty(ntot * hid * 4)
        dby = alloc_empty(B * hid * 4)

        launch(get_fn(mod_tc, "moe_bucket_tokens"), (1, 1, 1), (256, 1, 1), [
            dbids, dbw, dtasks, dtok, dsw, ctypes.c_uint32(B), ctypes.c_uint32(topk), ctypes.c_uint32(nexp), dorig
        ])
        launch(get_fn(mod_tc, "quantize_q8_0_blockmajor"), ((hid // 32 + 3) // 4, B, 1), (32, 4, 1), [
            dbx, dbxq, dbxm, ctypes.c_uint32(B), ctypes.c_uint32(hid // 32), ctypes.c_float(0.0)
        ])
        grid_y = nexp + (ntot // 32)
        launch(get_fn(mod_tc, "moe_gate_up_grouped_tc"), ((inter + 63) // 64, grid_y, 1), (32, 4, 1), [
            dguq, dgus, dbxq, dbxm, dtasks, dtok, dmact,
            ctypes.c_uint32(inter), ctypes.c_uint32(hid // 32), ctypes.c_uint32(B)
        ])
        launch(get_fn(mod_tc, "quantize_q8_0_blockmajor"), ((inter // 32 + 3) // 4, ntot, 1), (32, 4, 1), [
            dmact, dmxq, dmxm, ctypes.c_uint32(ntot), ctypes.c_uint32(inter // 32), ctypes.c_float(0.0)
        ])
        launch(get_fn(mod_tc, "moe_down_grouped_tc"), ((hid + 63) // 64, grid_y, 1), (32, 4, 1), [
            ddnq, ddns, dmxq, dmxm, dtasks, dorig, dsw, dpart,
            ctypes.c_uint32(hid), ctypes.c_uint32(inter // 32), ctypes.c_uint32(ntot)
        ])
        launch(get_fn(mod_tc, "sum_experts"), ((hid + 255) // 256, B, 1), (256, 1, 1), [
            dpart, dby, ctypes.c_uint32(hid), ctypes.c_uint32(topk)
        ])

        got_by = download(dby, (B, hid))
        free_dptr(dbx, dbxq, dbxm, dguq, dgus, ddnq, ddns, dbids, dbw, dtasks, dtok, dorig, dsw, dmact, dmxq, dmxm, dpart, dby)
        cos_b = float(np.dot(got_by.ravel(), ref_by.ravel()) / (np.linalg.norm(got_by) * np.linalg.norm(ref_by) + 1e-12))
        err_b = float(np.max(np.abs(got_by - ref_by)))
        assert cos_b > 0.999 and err_b < 0.05, f"grouped TC MoE ({nexp}E, D={hid}, I={inter}) cos={cos_b}, err={err_b}"
        print(f"  [PASS] moe_grouped_tc (B={B}, {nexp}E top-{topk}, D={hid}, I={inter}) max_err={err_b:.2e}, cos={cos_b:.6f}")


def test_hc_and_deltanet_flash_next_dims():
    # HC with D=2560, hc=4, hc_lr=320 (nb=10 -> generic HUM_GEN path)
    hc, hid, lr = 4, 2560, 320
    hcd = hc * hid
    hnorm = rng.standard_normal((hc, hid)).astype(np.float32) * 0.5
    w_dn = rng.standard_normal((lr, hcd)).astype(np.float32) * 0.02
    w_up = rng.standard_normal((hcd, lr)).astype(np.float32) * 0.02
    dn_wq, dn_ws, dn_deq = quant_q4_ref(w_dn)
    up_wq, up_ws, up_deq = quant_q4_ref(w_up)

    lr_ref = silu((dn_deq @ hnorm.reshape(-1)) / hc)
    up_ref = sigmoid((up_deq @ lr_ref).reshape(hc, hid))
    out_ref = np.mean(up_ref * hnorm, axis=0)

    dhn = alloc_upload(hnorm)
    dxq, dxm = alloc_empty(hcd), alloc_empty((hcd // 32) * 8)
    ddq, dds = alloc_upload(dn_wq), alloc_upload(dn_ws)
    duq, dus = alloc_upload(up_wq), alloc_upload(up_ws)
    dlr, dox = alloc_empty(lr * 4), alloc_empty(hid * 4)

    launch(get_fn(mod_gemv, "quantize_q8_0"), (hcd // 32, 1, 1), (32, 1, 1), [dhn, dxq, dxm])
    launch(get_fn(mod_hc, "hc_down_silu_dp4a"), ((lr + 3) // 4, 1, 1), (32, 4, 1), [
        ddq, dds, dxq, dxm, dlr, ctypes.c_uint32(lr), ctypes.c_uint32(hcd // 32), ctypes.c_float(1.0 / hc)
    ])
    launch(get_fn(mod_gemv, "quantize_q8_0"), (lr // 32, 1, 1), (32, 1, 1), [dlr, dxq, dxm])
    launch(get_fn(mod_hc, "hc_up_mix_dp4a"), ((hid + 3) // 4, 1, 1), (32, 4, 1), [
        duq, dus, dxq, dxm, dhn, dox, ctypes.c_uint32(hc), ctypes.c_uint32(hid), ctypes.c_uint32(lr // 32)
    ])
    got_x = download(dox, hid)
    free_dptr(dhn, dxq, dxm, ddq, dds, duq, dus, dlr, dox)
    err = float(np.max(np.abs(got_x - out_ref)))
    assert err < 5e-3, f"HC D=2560, lr=320 err={err}"
    print(f"  [PASS] hc_up_mix_dp4a (D=2560, lr=320) max_err={err:.2e}")

    # DeltaNet WY TC at Flash-Next heads: nkh=16, nvh=48 (ratio=3), hd=128, B=64
    nkh, nvh, hd, B = 16, 48, 128, 64
    qkv_dim = (2 * nkh + nvh) * hd
    nchunks = (B + 31) // 32
    qkv = (rng.standard_normal((B, qkv_dim)) * 0.35).astype(np.float32)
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

    launch(get_fn(mod_dn, "deltanet_prefill_chunk"), (nvh, hd // 32, 1), (32, 4, 1), [
        dqkv, da, db, dal, ddt, dst_ref, dout_ref,
        ctypes.c_uint32(B), ctypes.c_uint32(nkh), ctypes.c_uint32(nvh), ctypes.c_uint32(hd)
    ])
    launch(get_fn(mod_dn, "deltanet_wy_prep"), (nvh, nchunks, 1), (32, 4, 1), [
        dqkv, da, db, dal, ddt, dw, du, dqd, dkd, dm, dgexp,
        ctypes.c_uint32(B), ctypes.c_uint32(nkh), ctypes.c_uint32(nvh), ctypes.c_uint32(hd)
    ])
    launch(get_fn(mod_dn, "deltanet_wy_recur_tc"), (nvh, hd // 32, 1), (32, 4, 1), [
        dw, du, dqd, dkd, dm, dgexp, dst_wy, dout_wy,
        ctypes.c_uint32(B), ctypes.c_uint32(nvh), ctypes.c_uint32(hd)
    ])
    out_ref, st_ref = download(dout_ref, (B, nvh, hd)), download(dst_ref, (nvh, hd, hd))
    out_wy, st_wy = download(dout_wy, (B, nvh, hd)), download(dst_wy, (nvh, hd, hd))
    free_dptr(dqkv, da, db, dal, ddt, dst_ref, dout_ref, dst_wy, dout_wy, dw, du, dqd, dkd, dm, dgexp)
    err_o = float(np.max(np.abs(out_wy - out_ref)))
    cos_o = float(np.dot(out_wy.ravel(), out_ref.ravel()) / (np.linalg.norm(out_wy) * np.linalg.norm(out_ref) + 1e-12))
    assert err_o < 5e-3 and cos_o > 0.9999, f"deltanet 16->48 err_o={err_o}, cos={cos_o}"
    print(f"  [PASS] deltanet_wy_tc (nkh=16, nvh=48, hd=128) max_err={err_o:.2e}, cos={cos_o:.6f}")


def test_gqa_24_heads_grp12():
    nh, nkvh, hd, seq = 24, 2, 256, 37
    grp_sz = nh // nkvh  # 12 (> 8, requires 2 CTAs per KV head!)
    ctas_kv = (grp_sz + 7) // 8
    grid_x = nkvh * ctas_kv  # 4

    q = (rng.standard_normal((nh, hd)) * 0.4).astype(np.float32)
    gate = rng.standard_normal((nh, hd)).astype(np.float32)
    k = (rng.standard_normal((seq, nkvh, hd)) * 0.4).astype(np.float32)
    v = (rng.standard_normal((seq, nkvh, hd)) * 0.4).astype(np.float32)
    kq, ks, kdeq = quant_q4_ref(k)
    vq, vs, vdeq = quant_q4_ref(v)

    ref_dec = np.zeros((nh, hd), dtype=np.float32)
    for h in range(nh):
        kvh = h // grp_sz
        sc = (kdeq[:, kvh, :] @ q[h]) / math.sqrt(hd)
        w = np.exp(sc - np.max(sc))
        w /= np.sum(w)
        ref_dec[h] = (w @ vdeq[:, kvh, :]) * sigmoid(gate[h])

    dq, dg = alloc_upload(q), alloc_upload(gate)
    dkq, dks, dvq, dvs = alloc_upload(kq), alloc_upload(ks), alloc_upload(vq), alloc_upload(vs)
    dpos = alloc_upload(np.array([seq - 1], dtype=np.uint32))
    do = alloc_empty(q.nbytes)

    launch(get_fn(mod_attn, "gqa_attention_q4_sparse"), (grid_x, 1, 1), (32, 8, 1), [
        dq, dg, dkq, dks, dvq, dvs, ctypes.c_uint64(0), do, dpos,
        ctypes.c_uint32(nh), ctypes.c_uint32(nkvh), ctypes.c_uint32(hd), ctypes.c_uint32(512)
    ])
    got = download(do, (nh, hd))
    err = float(np.max(np.abs(got - ref_dec)))
    assert err < 1e-5, f"gqa_attention_q4_sparse 24h err={err}"
    print(f"  [PASS] gqa_attention_q4_sparse (24H/2KVH, grp=12) max_err={err:.2e}")

    # Split-K decode path
    nsplits = 8
    dpo = alloc_empty(nsplits * nh * hd * 4)
    dpml = alloc_empty(nsplits * nh * 8)
    launch(get_fn(mod_attn, "gqa_q4_sparse_splitk"), (grid_x, nsplits, 1), (32, 8, 1), [
        dq, dkq, dks, dvq, dvs, ctypes.c_uint64(0), dpo, dpml, dpos,
        ctypes.c_uint32(nh), ctypes.c_uint32(nkvh), ctypes.c_uint32(hd),
        ctypes.c_uint32(512), ctypes.c_uint32(nsplits)
    ])
    launch(get_fn(mod_attn, "gqa_q4_splitk_reduce"), (nh, 1, 1), (256, 1, 1), [
        dpo, dpml, dg, do, ctypes.c_uint32(nh), ctypes.c_uint32(hd), ctypes.c_uint32(nsplits)
    ])
    got_sk = download(do, (nh, hd))
    err_sk = float(np.max(np.abs(got_sk - ref_dec)))
    free_dptr(dq, dg, dkq, dks, dvq, dvs, dpos, do, dpo, dpml)
    assert err_sk < 1e-5, f"gqa_q4_sparse_splitk 24h err={err_sk}"
    print(f"  [PASS] gqa_q4_sparse_splitk (24H/2KVH, grp=12) max_err={err_sk:.2e}")

    # Batched DP4A prefill + FlashTC prefill (B=23, start_pos=17)
    B, start_pos = 23, 17
    tot_seq = start_pos + B
    bq = (rng.standard_normal((B, nh, hd)) * 0.4).astype(np.float32)
    bgate = rng.standard_normal((B, nh, hd)).astype(np.float32)
    bk = (rng.standard_normal((tot_seq, nkvh, hd)) * 0.4).astype(np.float32)
    bv = (rng.standard_normal((tot_seq, nkvh, hd)) * 0.4).astype(np.float32)
    bkq, bks, bkdeq = quant_q4_ref(bk)
    bvq, bvs, bvdeq = quant_q4_ref(bv)

    ref_b = np.zeros((B, nh, hd), dtype=np.float32)
    for s in range(B):
        pos = start_pos + s
        for h in range(nh):
            kvh = h // grp_sz
            sc = (bkdeq[:pos + 1, kvh, :] @ bq[s, h]) / math.sqrt(hd)
            w = np.exp(sc - np.max(sc))
            w /= np.sum(w)
            ref_b[s, h] = (w @ bvdeq[:pos + 1, kvh, :]) * sigmoid(bgate[s, h])

    dbq, dbg = alloc_upload(bq), alloc_upload(bgate)
    dbkq, dbks, dbvq, dbvs = alloc_upload(bkq), alloc_upload(bks), alloc_upload(bvq), alloc_upload(bvs)
    dbo = alloc_empty(bq.nbytes)

    launch(get_fn(mod_attn, "gqa_attention_q4_sparse_batched"), (grid_x, B, 1), (32, 8, 1), [
        dbq, dbg, dbkq, dbks, dbvq, dbvs, ctypes.c_uint64(0), dbo,
        ctypes.c_uint32(start_pos), ctypes.c_uint32(B), ctypes.c_uint32(nh),
        ctypes.c_uint32(nkvh), ctypes.c_uint32(hd), ctypes.c_uint32(512)
    ])
    got_bat = download(dbo, (B, nh, hd))
    cos_bat = float(np.dot(got_bat.ravel(), ref_b.ravel()) / (np.linalg.norm(got_bat) * np.linalg.norm(ref_b) + 1e-12))
    assert cos_bat > 0.9999, f"gqa_attention_q4_sparse_batched cos={cos_bat}"
    print(f"  [PASS] gqa_attention_q4_sparse_batched (24H/2KVH, grp=12) cos={cos_bat:.6f}")

    num_qblks = (B + 15) // 16
    launch(get_fn(mod_attn, "gqa_flash_q4_sparse_tc"), (nh // 4, num_qblks, 1), (32, 4, 1), [
        dbq, dbg, dbkq, dbks, dbvq, dbvs, ctypes.c_uint64(0), dbo,
        ctypes.c_uint32(start_pos), ctypes.c_uint32(B), ctypes.c_uint32(nh),
        ctypes.c_uint32(nkvh), ctypes.c_uint32(hd), ctypes.c_uint32(512)
    ])
    got_tc = download(dbo, (B, nh, hd))
    free_dptr(dbq, dbg, dbkq, dbks, dbvq, dbvs, dbo)
    cos_tc = float(np.dot(got_tc.ravel(), ref_b.ravel()) / (np.linalg.norm(got_tc) * np.linalg.norm(ref_b) + 1e-12))
    assert cos_tc > 0.9999, f"gqa_flash_q4_sparse_tc 24H cos={cos_tc}"
    print(f"  [PASS] gqa_flash_q4_sparse_tc (24H/2KVH, grp=12) cos={cos_tc:.6f}")


def test_end_to_end_synthetic_and_tokenizer():
    global ctx
    if ctx.value:
        assert lib.cuCtxDestroy_v2(ctx) == 0
        ctx = ctypes.c_void_p()
    gpu_bin = os.path.join(THIS_DIR, "build", "flash-next-gpu")
    worker_bin = os.path.join(THIS_DIR, "build", "flash-next-worker")
    if not (os.path.exists(gpu_bin) and os.path.exists(worker_bin)):
        print("  [SKIP] flash-next binaries not built yet")
        return

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "synth_fn.asmbin")
        ple_path = model_path + ".ple.bin"
        export_synthetic(model_path, profile="flash-next")

        # 1. Decode mode
        dec = subprocess.run(
            [gpu_bin, "-m", model_path, "--ple", ple_path, "-c", "2048", "-n", "16"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", check=True, timeout=60
        )
        m = re.search(r"Generated token IDs:\s*([0-9 ]+)", dec.stdout)
        assert m, f"Missing Generated token IDs in:\n{dec.stdout}"
        print(f"  [PASS] flash-next-gpu decode (512E top-10, 24H GQA, 48H DeltaNet): {m.group(1).strip()}")

        # 2. Default prefill vs --reference-prefill parity
        pf_def = subprocess.run(
            [gpu_bin, "-m", model_path, "--ple", ple_path, "-c", "2048", "--bench-prefill", "140", "-n", "12"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, timeout=60
        )
        pf_ref = subprocess.run(
            [gpu_bin, "-m", model_path, "--ple", ple_path, "-c", "2048", "--bench-prefill", "140", "--reference-prefill", "-n", "12"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, timeout=60
        )
        toks_def = pf_def.stdout.split(b"ms)\n", 1)[1].split(b"\nDecode speed:")[0]
        toks_ref = pf_ref.stdout.split(b"ms)\n", 1)[1].split(b"\nDecode speed:")[0]
        assert toks_def == toks_ref, f"Prefill parity mismatch: {toks_def!r} != {toks_ref!r}"
        print("  [PASS] flash-next-gpu prefill parity (Tensor Core vs --reference-prefill)")

        # 3. Q4W4 worker framed binary protocol
        req = (
            struct.pack("<I", 6)
            + struct.pack("<I", 5) + b"Hello"
            + struct.pack("<I", 0)
            + struct.pack("<I", 1) * 6
        )
        wk = subprocess.run(
            [worker_bin, model_path, ple_path],
            input=req, stdout=subprocess.PIPE, check=True, timeout=60
        )
        assert wk.stdout[:4] == b"Q4W4" and len(wk.stdout) > 16
        print(f"  [PASS] flash-next-worker Q4W4 protocol ({len(wk.stdout)} bytes)")

        # 4. Real Flash-Next tokenizer.json compatibility check if present on ai.home.arpa
        real_tok = os.path.expanduser("~/models/Qwen3.8-Flash-Next/tokenizer.json")
        if os.path.exists(real_tok):
            sys.path.insert(0, SCRIPTS_DIR)
            from export_weights import build_tokenizer_blob
            blob = build_tokenizer_blob(real_tok, 248320)
            assert len(blob) > 10_000_000
            print(f"  [PASS] real Qwen3.8-Flash-Next tokenizer.json blob ({len(blob) / 1e6:.2f} MB)")


if __name__ == "__main__":
    print("=== Running Qwen3.8-Flash-Next Kernel & End-to-End Parity Tests ===")
    test_q2_expert_expansion()
    test_decode_sparse_selection()
    test_moe_router_512_top10()
    test_moe_512_top10_decode_and_prefill()
    test_hc_and_deltanet_flash_next_dims()
    test_gqa_24_heads_grp12()
    test_end_to_end_synthetic_and_tokenizer()
    print("=== ALL QWEN3.8-FLASH-NEXT PARITY TESTS PASSED! ===")
