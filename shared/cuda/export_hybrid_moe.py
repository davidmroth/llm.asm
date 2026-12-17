#!/usr/bin/env python3
"""
export_hybrid_moe.py — Parameterized streaming safetensors -> .asmbin v3 (Q4_0) + PLE + Vision exporter.

Shared across Hybrid MoE profiles (Qwen4-35B-A3B / Qwen4MoE, Qwen3.8-Flash-Next / Qwen4Exp, etc.),
producing directly mmap-able files matching shared/cuda/model_format.inc:
  1. <out>.asmbin   — Header + Tokenizer + FP16 embed_tokens (host) + Q4_0 GPU slab
  2. <out>.ple.bin  — Host-mmap Per-Layer N-gram Embedding (PLE) table (0 VRAM)
  3. <out>.vision.bin (via --vision-only) — FP16 safetensors ViT sidecar
"""

import argparse
import json
import os
import struct
import sys
import tempfile
import time
import numpy as np

Q4_MAGIC = b"ASM4"
Q4_VERSION = 3
Q4_HDR_SIZE = 256
LD_SIZE = 288
PLE_MAGIC = b"PLE4"
PLE_VERSION = 1
PLE_HDR_SIZE = 512

TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15


SYNTHETIC_PROFILES = {
    "qwen4": {
        "D": 256,
        "HC": 4,
        "HC_LR": 64,
        "N_LAYERS": 4,
        "N_HEADS": 4,
        "N_KV_HEADS": 2,
        "HEAD_DIM": 64,
        "ROPE_DIM": 16,
        "LIN_KH": 4,
        "LIN_VH": 8,
        "LIN_HD": 32,
        "CONV_K": 4,
        "N_EXPERTS": 16,
        "TOP_K": 4,
        "MOE_INTER": 64,
        "SH_INTER": 64,
        "VOCAB": 512,
        "PLE_IDX": 1,
        "EOS_ID": 0,
        "IDX_NH": 4,
        "IDX_KVH": 1,
        "IDX_HD": 64,
        "IDX_BUDGET": 64,
        "IDX_COMP": 4,
    },
    # Full 512-expert top-10, 24-head GQA (grp_sz=12), 48-head DeltaNet (ratio=3),
    # 4-layer synthetic model (~236 MB GPU slab, runnable inside <500 MiB VRAM).
    "flash-next": {
        "D": 512,
        "HC": 4,
        "HC_LR": 160,
        "N_LAYERS": 4,
        "N_HEADS": 24,
        "N_KV_HEADS": 2,
        "HEAD_DIM": 64,
        "ROPE_DIM": 16,
        "LIN_KH": 16,
        "LIN_VH": 48,
        "LIN_HD": 32,
        "CONV_K": 4,
        "N_EXPERTS": 512,
        "TOP_K": 10,
        "MOE_INTER": 160,
        "SH_INTER": 160,
        "VOCAB": 512,
        "PLE_IDX": 1,
        "EOS_ID": 0,
        "IDX_NH": 4,
        "IDX_KVH": 1,
        "IDX_HD": 64,
        "IDX_BUDGET": 64,
        "IDX_COMP": 4,
    },
}


def align64(n: int) -> int:
    return (n + 63) & ~63


def compute_expert_bundle_sizes(hidden: int, moe_inter: int) -> tuple[int, int, int, int, int]:
    """Return byte sizes (gu_wq, gu_ws, dn_wq, dn_ws, total_bundle) for one Q4_0 MoE expert."""
    gu_wq_b = (2 * moe_inter) * (hidden // 2)
    gu_ws_b = (2 * moe_inter) * (hidden // 32) * 2
    dn_wq_b = hidden * (moe_inter // 2)
    dn_ws_b = hidden * (moe_inter // 32) * 2
    return gu_wq_b, gu_ws_b, dn_wq_b, dn_ws_b, gu_wq_b + gu_ws_b + dn_wq_b + dn_ws_b


def write_layer_expert_bundles_chunks(
    f,
    gu_f32: np.ndarray,
    dn_f32: np.ndarray,
    n_experts: int,
    hidden: int,
    moe_inter: int,
    chunk_experts: int = 64,
):
    """Stream-quantize and write [n_experts] contiguous per-expert bundles without large peak buffers."""
    gu_wq_b, gu_ws_b, dn_wq_b, dn_ws_b, _ = compute_expert_bundle_sizes(hidden, moe_inter)
    for e0 in range(0, n_experts, chunk_experts):
        e1 = min(n_experts, e0 + chunk_experts)
        cnt = e1 - e0
        gu_wq, gu_ws = quantize_q4_0_split(gu_f32[e0:e1])
        dn_wq, dn_ws = quantize_q4_0_split(dn_f32[e0:e1])
        gu_wq_v = np.frombuffer(gu_wq, dtype=np.uint8).reshape(cnt, gu_wq_b)
        gu_ws_v = np.frombuffer(gu_ws, dtype=np.uint8).reshape(cnt, gu_ws_b)
        dn_wq_v = np.frombuffer(dn_wq, dtype=np.uint8).reshape(cnt, dn_wq_b)
        dn_ws_v = np.frombuffer(dn_ws, dtype=np.uint8).reshape(cnt, dn_ws_b)
        bundles = np.concatenate([gu_wq_v, gu_ws_v, dn_wq_v, dn_ws_v], axis=1)
        f.write(np.ascontiguousarray(bundles).tobytes())


def write_layer_expert_bundles(
    f,
    exp_slab_start: int,
    gu_f32: np.ndarray,
    dn_f32: np.ndarray,
    n_experts: int,
    hidden: int,
    moe_inter: int,
) -> tuple[int, int, int, int]:
    """Write [n_experts] contiguous per-expert bundles and return relative (gu_wq, gu_ws, dn_wq, dn_ws) offsets."""
    gu_wq_b, gu_ws_b, dn_wq_b, _, _ = compute_expert_bundle_sizes(hidden, moe_inter)
    layer_off = pad64_file(f) - exp_slab_start
    write_layer_expert_bundles_chunks(f, gu_f32, dn_f32, n_experts, hidden, moe_inter)
    off_gu_ws = layer_off + gu_wq_b
    off_dn_wq = off_gu_ws + gu_ws_b
    off_dn_ws = off_dn_wq + dn_wq_b
    return layer_off, off_gu_ws, off_dn_wq, off_dn_ws


def write_layer_expert_bundles_streaming(
    f,
    exp_slab_start: int,
    reader: "SafetensorsReader",
    lp: str,
    n_experts: int,
    hidden: int,
    moe_inter: int,
    chunk_experts: int = 64,
) -> tuple[int, int, int, int]:
    """Stream one layer's routed experts directly from safetensors slices to disk (<1 GB peak RAM)."""
    gu_wq_b, gu_ws_b, dn_wq_b, _, _ = compute_expert_bundle_sizes(hidden, moe_inter)
    layer_off = pad64_file(f) - exp_slab_start
    for e0 in range(0, n_experts, chunk_experts):
        e1 = min(n_experts, e0 + chunk_experts)
        gu_slice = reader.read_outer_slice_f32(f"{lp}.mlp.experts.gate_up_proj", e0, e1)
        dn_slice = reader.read_outer_slice_f32(f"{lp}.mlp.experts.down_proj", e0, e1)
        write_layer_expert_bundles_chunks(f, gu_slice, dn_slice, e1 - e0, hidden, moe_inter, chunk_experts=chunk_experts)
        del gu_slice, dn_slice
    off_gu_ws = layer_off + gu_wq_b
    off_dn_wq = off_gu_ws + gu_ws_b
    off_dn_ws = off_dn_wq + dn_wq_b
    return layer_off, off_gu_ws, off_dn_wq, off_dn_ws


def pad64_file(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def quantize_q4_0_split(w: np.ndarray) -> tuple[bytes, bytes]:
    """Quantize [..., K] float32 matrix into split Q4_0:
       - wq: unsigned 4-bit nibbles (q in 0..15, signed = q - 8), 2 per byte
             byte b: low nibble = elem 2*b, high nibble = elem 2*b + 1
       - ws: IEEE-754 fp16 block scales (block size = 32)
    """
    orig_shape = w.shape
    K = orig_shape[-1]
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    M = int(np.prod(orig_shape[:-1]))
    nb = K // 32

    blocks_2d = w.reshape(M, nb, 32)
    packed_out = np.empty((M, nb, 16), dtype=np.uint8)
    scale_out = np.empty((M, nb), dtype="<f2")

    chunk_rows = 4096
    for s in range(0, M, chunk_rows):
        e = min(M, s + chunk_rows)
        blocks = blocks_2d[s:e].astype(np.float32, copy=False)
        amax = np.max(np.abs(blocks), axis=2)
        scale_f32 = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(0.0)).astype(np.float32)
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.zeros_like(scale_eff)
        np.divide(np.float32(1.0), scale_eff, out=inv_scale, where=scale_eff > 0.0)

        q_signed = np.clip(np.rint(blocks * inv_scale[:, :, None]), -8, 7).astype(np.int16)
        q_u4 = (q_signed + 8).astype(np.uint8).reshape(e - s, nb, 16, 2)
        packed_out[s:e] = q_u4[:, :, :, 0] | (q_u4[:, :, :, 1] << 4)
        scale_out[s:e] = scale_f16.astype("<f2")

    return packed_out.tobytes(), scale_out.tobytes()


class SafetensorsReader:
    """Lazy shard reader for HuggingFace sharded safetensors checkpoints."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(idx_path, "r", encoding="utf-8") as f:
            self.weight_map = json.load(f)["weight_map"]
        self._headers: dict[str, tuple[dict, int]] = {}

    def _get_header(self, shard_name: str):
        if shard_name not in self._headers:
            path = os.path.join(self.model_dir, shard_name)
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._headers[shard_name] = (hdr, 8 + hlen)
        return self._headers[shard_name]

    @staticmethod
    def _decode_raw(raw: bytes, dtype: str, shape: tuple[int, ...], name: str) -> np.ndarray:
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        if dtype == "I64":
            return np.frombuffer(raw, dtype=np.int64).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def read_f32(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        hdr, data_off = self._get_header(shard)
        meta = hdr[name]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        with open(os.path.join(self.model_dir, shard), "rb") as f:
            f.seek(data_off + start)
            raw = f.read(end - start)
        return self._decode_raw(raw, meta["dtype"], shape, name)

    def read_outer_slice_f32(self, name: str, start_idx: int, end_idx: int) -> np.ndarray:
        """Read tensor[start_idx:end_idx] along axis 0 directly from disk without loading full tensor."""
        shard = self.weight_map[name]
        hdr, data_off = self._get_header(shard)
        meta = hdr[name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        outer = shape[0]
        assert 0 <= start_idx < end_idx <= outer, f"Slice [{start_idx}:{end_idx}] out of range for {name} shape {shape}"
        start, end = meta["data_offsets"]
        total_bytes = end - start
        stride_bytes = total_bytes // outer
        read_start = data_off + start + start_idx * stride_bytes
        read_bytes = (end_idx - start_idx) * stride_bytes
        with open(os.path.join(self.model_dir, shard), "rb") as f:
            f.seek(read_start)
            raw = f.read(read_bytes)
        slice_shape = (end_idx - start_idx,) + shape[1:]
        return self._decode_raw(raw, dtype, slice_shape, name)

    def read_raw_fp16_bytes(self, name: str) -> bytes:
        arr = self.read_f32(name)
        return arr.astype("<f2").tobytes()


class GpuSlabWriter:
    """Appends 64-byte aligned tensors to the GPU slab and tracks relative offsets."""

    def __init__(self, f, slab_start: int):
        self.f = f
        self.slab_start = slab_start

    def _rel_pos(self) -> int:
        pos = pad64_file(self.f)
        return pos - self.slab_start

    def write_f32(self, arr: np.ndarray) -> int:
        off = self._rel_pos()
        self.f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        return off

    def write_q4(self, arr: np.ndarray) -> tuple[int, int]:
        wq_bytes, ws_bytes = quantize_q4_0_split(arr)
        wq_off = self._rel_pos()
        self.f.write(wq_bytes)
        ws_off = self._rel_pos()
        self.f.write(ws_bytes)
        return wq_off, ws_off

    def write_bytes(self, data: bytes) -> int:
        off = self._rel_pos()
        self.f.write(data)
        return off

    def total_bytes(self) -> int:
        return pad64_file(self.f) - self.slab_start


def build_minimal_synthetic_tokenizer(vocab_size: int) -> bytes:
    """Builds a minimal valid llm.asm tokenizer section for synthetic testing."""
    b2t = np.arange(256, dtype=np.uint32)
    offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    raw = bytearray()
    for tid in range(vocab_size):
        offsets[tid] = len(raw)
        raw.append(tid & 0xFF)
    offsets[vocab_size] = len(raw)

    ht_keys = np.zeros(HT_SIZE, dtype=np.uint64)
    ht_merged = np.zeros(HT_SIZE, dtype=np.uint32)
    ht_rank = np.full(HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)

    off_b2t = TOK_HEADER_SIZE
    off_offsets = align64(off_b2t + b2t.nbytes)
    off_bytes = align64(off_offsets + offsets.nbytes)
    off_ht = align64(off_bytes + len(raw))

    out = bytearray(off_ht + HT_SIZE * 16)
    struct.pack_into("<QQQQ", out, 0, off_b2t, off_offsets, off_bytes, off_ht)
    out[off_b2t : off_b2t + b2t.nbytes] = b2t.tobytes()
    out[off_offsets : off_offsets + offsets.nbytes] = offsets.tobytes()
    out[off_bytes : off_bytes + len(raw)] = raw
    ht_struct = np.zeros(HT_SIZE, dtype=[("k", "<u8"), ("m", "<u4"), ("r", "<u4")])
    ht_struct["k"] = ht_keys
    ht_struct["m"] = ht_merged
    ht_struct["r"] = ht_rank
    out[off_ht : off_ht + ht_struct.nbytes] = ht_struct.tobytes()
    return bytes(out)


def export_synthetic(out_path: str, profile: str = "qwen4", host_experts: bool = False):
    """Generates a tiny valid hybrid-MoE .asmbin v3 + .ple.bin for GPU unit tests."""
    if profile not in SYNTHETIC_PROFILES:
        raise ValueError(f"Unknown synthetic profile {profile!r}; expected one of {sorted(SYNTHETIC_PROFILES)}")
    cfg = SYNTHETIC_PROFILES[profile]
    rng = np.random.default_rng(42)
    D = cfg["D"]
    HC = cfg["HC"]
    HC_D = D * HC
    HC_LR = cfg["HC_LR"]
    N_LAYERS = cfg["N_LAYERS"]
    N_HEADS = cfg["N_HEADS"]
    N_KV_HEADS = cfg["N_KV_HEADS"]
    HEAD_DIM = cfg["HEAD_DIM"]
    ROPE_DIM = cfg["ROPE_DIM"]
    LIN_KH = cfg["LIN_KH"]
    LIN_VH = cfg["LIN_VH"]
    LIN_HD = cfg["LIN_HD"]
    CONV_K = cfg["CONV_K"]
    N_EXPERTS = cfg["N_EXPERTS"]
    TOP_K = cfg["TOP_K"]
    MOE_INTER = cfg["MOE_INTER"]
    SH_INTER = cfg["SH_INTER"]
    VOCAB = cfg["VOCAB"]
    PLE_IDX = cfg["PLE_IDX"]
    EOS_ID = cfg["EOS_ID"]
    IDX_NH = cfg["IDX_NH"]
    IDX_KVH = cfg["IDX_KVH"]
    IDX_HD = cfg["IDX_HD"]
    IDX_BUDGET = cfg["IDX_BUDGET"]
    IDX_COMP = cfg["IDX_COMP"]

    def randn(*shape, scale=0.02):
        if profile == "qwen4":
            return (rng.standard_normal(shape) * scale).astype(np.float32)
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)

    ple_path = out_path + ".ple.bin"
    with open(ple_path, "wb") as pf:
        mults = np.array([1315423911, 2654435761, 2246822519], dtype=np.uint64)
        vsizes = np.array([101, 103, 107, 109, 113, 127, 131, 137,
                           139, 149, 151, 157, 163, 167, 173, 179], dtype=np.uint64)
        offs = np.zeros(16, dtype=np.uint64)
        total_rows = 0
        for i in range(16):
            offs[i] = total_rows
            total_rows += int(vsizes[i])
        hdr = bytearray(PLE_HDR_SIZE)
        struct.pack_into("<4sIIIIIII", hdr, 0, PLE_MAGIC, PLE_VERSION, 3, 8, 16, D // 16, EOS_ID, 0)
        hdr[32 : 32 + 24] = mults.astype("<u8").tobytes()
        hdr[64 : 64 + 128] = vsizes.astype("<u8").tobytes()
        hdr[192 : 192 + 128] = offs.astype("<u8").tobytes()
        struct.pack_into("<Q", hdr, 320, PLE_HDR_SIZE)
        pf.write(hdr)
        table = randn(total_rows, D // 16, scale=0.05).astype("<f2")
        pf.write(table.tobytes())

    with open(out_path, "wb") as f:
        f.write(b"\x00" * Q4_HDR_SIZE)
        off_tok = pad64_file(f)
        f.write(build_minimal_synthetic_tokenizer(VOCAB))

        off_embed = pad64_file(f)
        f.write(randn(VOCAB, D, scale=0.05).astype("<f2").tobytes())

        off_layer_desc = pad64_file(f)
        f.write(b"\x00" * (N_LAYERS * LD_SIZE))

        off_gpu_slab = pad64_file(f)
        slab = GpuSlabWriter(f, off_gpu_slab)

        layer_descs = []
        host_expert_layers = []
        for L in range(N_LAYERS):
            is_full = 1 if (L % 4 == 3) else 0
            has_ple = 1 if (L == PLE_IDX) else 0
            ld = bytearray(LD_SIZE)
            struct.pack_into("<II", ld, 0, is_full, has_ple)

            ahc_norm = slab.write_f32(randn(HC_D))
            ahc_dn_q, ahc_dn_s = slab.write_q4(randn(HC_LR, HC_D))
            ahc_up_q, ahc_up_s = slab.write_q4(randn(HC_D, HC_LR))
            ahc_inj = slab.write_f32(randn(HC, HC_D))
            struct.pack_into("<QQQQQQ", ld, 8, ahc_norm, ahc_dn_q, ahc_dn_s, ahc_up_q, ahc_up_s, ahc_inj)

            if is_full == 0:
                qkv_dim = LIN_KH * LIN_HD * 2 + LIN_VH * LIN_HD
                v_dim = LIN_VH * LIN_HD
                a0_q, a0_s = slab.write_q4(randn(qkv_dim, D))
                a1_q, a1_s = slab.write_q4(randn(v_dim, D))
                a2_q, a2_s = slab.write_q4(randn(D, v_dim))
                a3 = slab.write_f32(randn(LIN_VH, D))
                a4 = slab.write_f32(randn(LIN_VH, D))
                a5 = slab.write_f32(randn(qkv_dim, CONV_K))
                a6 = slab.write_f32(randn(LIN_VH))
                a7 = slab.write_f32(np.ones(LIN_VH, dtype=np.float32))
                a8 = slab.write_f32(np.ones(LIN_HD, dtype=np.float32))
                struct.pack_into("<QQQQQQQQQQQQ", ld, 56, a0_q, a0_s, a1_q, a1_s, a2_q, a2_s, a3, a4, a5, a6, a7, a8)
            else:
                q_dim = N_HEADS * HEAD_DIM * 2
                kv_dim = N_KV_HEADS * HEAD_DIM
                a0_q, a0_s = slab.write_q4(randn(q_dim, D))
                a1_q, a1_s = slab.write_q4(randn(kv_dim, D))
                a2_q, a2_s = slab.write_q4(randn(kv_dim, D))
                a3, a4 = slab.write_q4(randn(D, N_HEADS * HEAD_DIM))
                a5 = slab.write_f32(randn(HEAD_DIM))
                a6 = slab.write_f32(randn(HEAD_DIM))
                iqk_q, iqk_s = slab.write_q4(randn((IDX_NH + IDX_KVH) * IDX_HD, D))
                iqln = slab.write_f32(randn(IDX_HD))
                ikln = slab.write_f32(randn(IDX_HD))
                a7 = slab.write_bytes(struct.pack("<QQQQ", iqk_q, iqk_s, iqln, ikln))
                struct.pack_into("<QQQQQQQQQQQ", ld, 56, a0_q, a0_s, a1_q, a1_s, a2_q, a2_s, a3, a4, a5, a6, a7)

            mhc_norm = slab.write_f32(randn(HC_D))
            mhc_dn_q, mhc_dn_s = slab.write_q4(randn(HC_LR, HC_D))
            mhc_up_q, mhc_up_s = slab.write_q4(randn(HC_D, HC_LR))
            mhc_inj = slab.write_f32(randn(HC, HC_D))
            struct.pack_into("<QQQQQQ", ld, 152, mhc_norm, mhc_dn_q, mhc_dn_s, mhc_up_q, mhc_up_s, mhc_inj)

            router = slab.write_f32(randn(N_EXPERTS, D))
            gu_arr = randn(N_EXPERTS, 2 * MOE_INTER, D)
            dn_arr = randn(N_EXPERTS, D, MOE_INTER)
            if not host_experts:
                gu_q, gu_s = slab.write_q4(gu_arr)
                dn_q, dn_s = slab.write_q4(dn_arr)
            else:
                host_expert_layers.append((gu_arr, dn_arr))
                gu_q = gu_s = dn_q = dn_s = 0
            sgu_q, sgu_s = slab.write_q4(randn(2 * SH_INTER, D))
            sdn_q, sdn_s = slab.write_q4(randn(D, SH_INTER))
            sgate = slab.write_f32(randn(D))
            struct.pack_into("<QQQQQQQQQQ", ld, 200, router, gu_q, gu_s, dn_q, dn_s, sgu_q, sgu_s, sdn_q, sdn_s, sgate)
            layer_descs.append(ld)

        ple_k_q, ple_k_s = slab.write_q4(randn(HC_D, D))
        ple_v_q, ple_v_s = slab.write_q4(randn(D, D))
        ple_nk = slab.write_f32(randn(HC_D))
        ple_nq = slab.write_f32(randn(HC_D))
        ple_nc = slab.write_f32(randn(HC_D))
        ple_cv = slab.write_f32(randn(HC_D, CONV_K))
        off_ple_gpu = slab.write_bytes(
            struct.pack("<QQQQQQQQ", ple_k_q, ple_k_s, ple_v_q, ple_v_s, ple_nk, ple_nq, ple_nc, ple_cv)
        )

        fhc_norm = slab.write_f32(randn(HC_D))
        fhc_dn_q, fhc_dn_s = slab.write_q4(randn(HC_LR, HC_D))
        fhc_up_q, fhc_up_s = slab.write_q4(randn(HC_D, HC_LR))
        off_final_hc = slab.write_bytes(struct.pack("<QQQQQ", fhc_norm, fhc_dn_q, fhc_dn_s, fhc_up_q, fhc_up_s))

        lm_q, lm_s = slab.write_q4(randn(VOCAB, D))
        gpu_slab_bytes = slab.total_bytes()

        flags = 1 if host_experts else 0
        off_exp_slab = 0
        exp_slab_bytes = 0
        exp_bundle_bytes = 0
        if host_experts:
            _, _, _, _, exp_bundle_bytes = compute_expert_bundle_sizes(D, MOE_INTER)
            off_exp_slab = pad64_file(f)
            for L, (gu_arr, dn_arr) in enumerate(host_expert_layers):
                gu_q, gu_s, dn_q, dn_s = write_layer_expert_bundles(
                    f, off_exp_slab, gu_arr, dn_arr, N_EXPERTS, D, MOE_INTER
                )
                struct.pack_into("<QQQQ", layer_descs[L], 208, gu_q, gu_s, dn_q, dn_s)
            exp_slab_bytes = pad64_file(f) - off_exp_slab

        file_size = f.tell()

        f.seek(off_layer_desc)
        for ld in layer_descs:
            f.write(bytes(ld))

        hdr = bytearray(Q4_HDR_SIZE)
        struct.pack_into(
            "<4s24IffIQQQQQQQQQQ6IQQQ",
            hdr,
            0,
            Q4_MAGIC, Q4_VERSION, D, HC, HC_LR, N_LAYERS, 4,
            N_HEADS, N_KV_HEADS, HEAD_DIM, ROPE_DIM,
            LIN_KH, LIN_VH, LIN_HD, CONV_K,
            N_EXPERTS, TOP_K, MOE_INTER, SH_INTER, VOCAB,
            PLE_IDX, CONV_K, 3, EOS_ID, HT_MASK,
            1e-6, 10000000.0, flags,
            off_tok, off_embed, off_gpu_slab, gpu_slab_bytes,
            off_layer_desc, off_final_hc, lm_q, lm_s, off_ple_gpu, file_size,
            IDX_NH, IDX_KVH, IDX_HD, IDX_BUDGET, IDX_COMP,
            0, off_exp_slab, exp_slab_bytes, exp_bundle_bytes,
        )
        f.seek(0)
        f.write(hdr)

    extra = f", EXP slab {exp_slab_bytes / 1e6:.2f} MB" if host_experts else ""
    print(f"Wrote synthetic {profile} .asmbin ({file_size / 1e6:.2f} MB, GPU slab {gpu_slab_bytes / 1e6:.2f} MB{extra}) + {ple_path}")


def write_qsa_indexer_desc(slab: GpuSlabWriter, reader: SafetensorsReader, lp: str) -> int:
    """Writes one layer's self_attn.indexer weights + QSA_IDX_DESC to slab; returns rel offset."""
    iqk_q, iqk_s = slab.write_q4(reader.read_f32(f"{lp}.self_attn.indexer.index_qk_proj.weight"))
    iqln = slab.write_f32(reader.read_f32(f"{lp}.self_attn.indexer.q_layernorm.weight"))
    ikln = slab.write_f32(reader.read_f32(f"{lp}.self_attn.indexer.k_layernorm.weight"))
    return slab.write_bytes(struct.pack("<QQQQ", iqk_q, iqk_s, iqln, ikln))


def patch_indexer(model_dir: str, out_path: str):
    """Fast in-place patch appending QSA indexer weights (~7.4 MB) to an existing .asmbin v3."""
    t0 = time.time()
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        tc = json.load(f)["text_config"]
    idx_nh = tc.get("indexer_n_heads", 4)
    idx_kvh = tc.get("indexer_kv_heads", 1)
    idx_hd = tc.get("indexer_head_dim", 128)
    idx_budget = tc.get("indexer_budget", 2048)
    idx_comp = tc.get("indexer_compress_ratio", 4)

    reader = SafetensorsReader(model_dir)
    with open(out_path, "r+b") as f:
        hdr = bytearray(f.read(Q4_HDR_SIZE))
        magic, version = struct.unpack_from("<4sI", hdr, 0)
        assert magic == Q4_MAGIC and version == Q4_VERSION, "Invalid .asmbin v3 file"
        n_layers = struct.unpack_from("<I", hdr, 20)[0]
        off_gpu_slab, gpu_slab_bytes, off_layer_desc = struct.unpack_from("<QQQ", hdr, 128)

        f.seek(off_layer_desc)
        descs = [bytearray(f.read(LD_SIZE)) for _ in range(n_layers)]

        already_patched = all(
            struct.unpack_from("<Q", ld, 136)[0] != 0
            for ld in descs
            if struct.unpack_from("<I", ld, 0)[0] == 1
        )
        hdr_idx = struct.unpack_from("<5I", hdr, 192)
        if already_patched and hdr_idx[2] == idx_hd:
            print(f"QSA indexer already present in {out_path}; nothing to do.")
            return

        f.seek(off_gpu_slab + gpu_slab_bytes)
        slab = GpuSlabWriter(f, off_gpu_slab)
        patched_count = 0
        for L, ld in enumerate(descs):
            is_full = struct.unpack_from("<I", ld, 0)[0]
            if is_full != 1:
                continue
            if struct.unpack_from("<Q", ld, 136)[0] == 0:
                a7 = write_qsa_indexer_desc(slab, reader, f"model.language_model.layers.{L}")
                struct.pack_into("<Q", ld, 136, a7)
                patched_count += 1

        new_slab_bytes = slab.total_bytes()
        new_file_size = f.tell()

        f.seek(off_layer_desc)
        for ld in descs:
            f.write(ld)

        struct.pack_into("<Q", hdr, 136, new_slab_bytes)
        struct.pack_into("<Q", hdr, 184, new_file_size)
        struct.pack_into("<5I", hdr, 192, idx_nh, idx_kvh, idx_hd, idx_budget, idx_comp)
        f.seek(0)
        f.write(hdr)

    added_mb = (new_slab_bytes - gpu_slab_bytes) / 1e6
    print(f"Patched {patched_count} full-attn layers in {time.time() - t0:.2f}s (+{added_mb:.2f} MB -> {new_file_size / 1e9:.2f} GB)")


def export_vision(model_dir, out):
    """Write an independent FP16 safetensors sidecar without touching the decoder."""
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    vision = cfg["vision_config"]
    if vision["out_hidden_size"] != cfg["text_config"]["hidden_size"]:
        raise ValueError("Vision merger output does not match decoder width")
    reader = SafetensorsReader(model_dir)
    names = {"model.visual.pos_embed.weight"}
    modules = ["patch_embed.proj", "merger.norm", "merger.linear_fc1", "merger.linear_fc2"]
    for i in range(vision["depth"]):
        modules.extend(f"blocks.{i}.{layer}" for layer in (
            "norm1", "norm2", "attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"))
    names.update(f"model.visual.{module}.{param}" for module in modules for param in ("weight", "bias"))
    actual = {name for name in reader.weight_map if name.startswith("model.visual.")}
    if names != actual:
        raise ValueError(f"Unexpected vision tensor set: {sorted(names ^ actual)}")

    header = {"__metadata__": {"vision_config": json.dumps(vision)}}
    offset = 0
    for name in sorted(names):
        shard, _ = reader._get_header(reader.weight_map[name])
        shape = shard[name]["shape"]
        size = 2 * int(np.prod(shape))
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    raw += b" " * (align64(8 + len(raw)) - 8 - len(raw))
    path = out + ".vision.bin"
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path) or ".") as tmp:
        staging = os.path.join(tmp, "vision.bin")
        with open(staging, "wb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
            for name in sorted(names):
                f.write(reader.read_raw_fp16_bytes(name))
        os.replace(staging, path)
    print(f"Exported {len(names)} vision tensors to {path}")


def export_model(
    model_dir: str,
    out_path: str,
    host_experts: bool = False,
    max_layers: int | None = None,
    no_ple: bool = False,
):
    t0 = time.time()
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        full_cfg = json.load(f)
    tc = full_cfg["text_config"]

    D = tc["hidden_size"]
    HC = tc["hc_count"]
    HC_LR = tc["hc_lowrank"]
    N_LAYERS = tc["num_hidden_layers"]
    if max_layers is not None:
        N_LAYERS = min(N_LAYERS, max_layers)
    FULL_INT = tc["full_attention_interval"]
    N_HEADS = tc["num_attention_heads"]
    N_KV_HEADS = tc["num_key_value_heads"]
    HEAD_DIM = tc["head_dim"]
    ROPE_DIM = int(HEAD_DIM * tc.get("partial_rotary_factor", 0.25))
    LIN_KH = tc["linear_num_key_heads"]
    LIN_VH = tc["linear_num_value_heads"]
    LIN_HD = tc["linear_key_head_dim"]
    CONV_K = tc["linear_conv_kernel_dim"]
    N_EXPERTS = tc["num_experts"]
    TOP_K = tc["num_experts_per_tok"]
    MOE_INTER = tc["moe_intermediate_size"]
    SH_INTER = tc["shared_expert_intermediate_size"]
    VOCAB = tc["vocab_size"]
    PLE_IDS = tc.get("ple_layer_ids", [])
    PLE_IDX = (PLE_IDS[0] - 1) if PLE_IDS else 0xFFFFFFFF
    if no_ple or PLE_IDX >= N_LAYERS:
        PLE_IDX = 0xFFFFFFFF
    PLE_CONV_K = tc.get("ple_conv_kernel_size", 4)
    NGRAM_SIZE = tc.get("ngram_size", 3)
    EOS_ID = tc["eos_token_id"] if isinstance(tc["eos_token_id"], int) else tc["eos_token_id"][0]
    RMS_EPS = float(tc["rms_norm_eps"])
    ROPE_THETA = float(tc["rope_parameters"]["rope_theta"])
    IDX_NH = tc.get("indexer_n_heads", 4)
    IDX_KVH = tc.get("indexer_kv_heads", 1)
    IDX_HD = tc.get("indexer_head_dim", 128)
    IDX_BUDGET = tc.get("indexer_budget", 2048)
    IDX_COMP = tc.get("indexer_compress_ratio", 4)

    reader = SafetensorsReader(model_dir)

    if PLE_IDX != 0xFFFFFFFF:
        ple_path = out_path + ".ple.bin"
        prefix = f"model.language_model.layers.{PLE_IDX}.ple.ple_embedding"
        mults = reader.read_f32(f"{prefix}.layer_multipliers").astype(np.uint64)
        vsizes = reader.read_f32(f"{prefix}.ngram_heads_vocab_sizes").astype(np.uint64)
        offs = reader.read_f32(f"{prefix}.ngram_heads_offsets").astype(np.uint64)
        n_shards = tc.get("split_ngram_parts", 128)
        n_heads = (NGRAM_SIZE - 1) * tc.get("heads_per_ngram", 8)
        print(f"Exporting PLE table ({n_shards} shards) -> {ple_path} ...")
        with open(ple_path, "wb") as pf:
            hdr = bytearray(PLE_HDR_SIZE)
            struct.pack_into(
                "<4sIIIIIII", hdr, 0, PLE_MAGIC, PLE_VERSION,
                NGRAM_SIZE, tc.get("heads_per_ngram", 8), n_heads, tc["ple_embed_dim"] // n_heads, EOS_ID, 0
            )
            hdr[32 : 32 + mults.nbytes] = mults.astype("<u8").tobytes()
            hdr[64 : 64 + vsizes.nbytes] = vsizes.astype("<u8").tobytes()
            hdr[192 : 192 + offs.nbytes] = offs.astype("<u8").tobytes()
            struct.pack_into("<Q", hdr, 320, PLE_HDR_SIZE)
            pf.write(hdr)
            for s in range(n_shards):
                raw = reader.read_raw_fp16_bytes(f"{prefix}.ngram_embedding.shard_{s}.weight")
                pf.write(raw)
                if (s + 1) % 32 == 0:
                    print(f"  PLE shards {s + 1}/{n_shards}")

    scripts_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from export_weights import build_tokenizer_blob

    tok_blob = build_tokenizer_blob(os.path.join(model_dir, "tokenizer.json"), VOCAB)

    with open(out_path, "wb") as f:
        f.write(b"\x00" * Q4_HDR_SIZE)
        off_tok = pad64_file(f)
        f.write(tok_blob)

        print("Exporting host embed_tokens (FP16)...")
        off_embed = pad64_file(f)
        f.write(reader.read_raw_fp16_bytes("model.language_model.embed_tokens.weight"))

        off_layer_desc = pad64_file(f)
        f.write(b"\x00" * (N_LAYERS * LD_SIZE))

        off_gpu_slab = pad64_file(f)
        slab = GpuSlabWriter(f, off_gpu_slab)

        layer_descs = []
        for L in range(N_LAYERS):
            lp = f"model.language_model.layers.{L}"
            is_full = 1 if tc["layer_types"][L] == "full_attention" else 0
            has_ple = 1 if (L == PLE_IDX) else 0
            print(f"Exporting layer {L + 1}/{N_LAYERS} ({'full_attn' if is_full else 'linear_attn'})...")

            ld = bytearray(LD_SIZE)
            struct.pack_into("<II", ld, 0, is_full, has_ple)

            ahc_norm = slab.write_f32(reader.read_f32(f"{lp}.attn_hyper_connection.hc_norm.weight"))
            ahc_dn_q, ahc_dn_s = slab.write_q4(reader.read_f32(f"{lp}.attn_hyper_connection.input_mix_weight_down.weight"))
            ahc_up_q, ahc_up_s = slab.write_q4(reader.read_f32(f"{lp}.attn_hyper_connection.input_mix_weight_up.weight"))
            ahc_inj = slab.write_f32(reader.read_f32(f"{lp}.attn_hyper_connection.block_inject_weight.weight"))
            struct.pack_into("<QQQQQQ", ld, 8, ahc_norm, ahc_dn_q, ahc_dn_s, ahc_up_q, ahc_up_s, ahc_inj)

            if is_full == 0:
                a0_q, a0_s = slab.write_q4(reader.read_f32(f"{lp}.linear_attn.in_proj_qkv.weight"))
                a1_q, a1_s = slab.write_q4(reader.read_f32(f"{lp}.linear_attn.in_proj_z.weight"))
                a2_q, a2_s = slab.write_q4(reader.read_f32(f"{lp}.linear_attn.out_proj.weight"))
                a3 = slab.write_f32(reader.read_f32(f"{lp}.linear_attn.in_proj_a.weight"))
                a4 = slab.write_f32(reader.read_f32(f"{lp}.linear_attn.in_proj_b.weight"))
                a5 = slab.write_f32(reader.read_f32(f"{lp}.linear_attn.conv1d.weight").squeeze(1))
                a6 = slab.write_f32(reader.read_f32(f"{lp}.linear_attn.A_log"))
                a7 = slab.write_f32(reader.read_f32(f"{lp}.linear_attn.dt_bias"))
                a8 = slab.write_f32(reader.read_f32(f"{lp}.linear_attn.norm.weight"))
                struct.pack_into("<QQQQQQQQQQQQ", ld, 56, a0_q, a0_s, a1_q, a1_s, a2_q, a2_s, a3, a4, a5, a6, a7, a8)
            else:
                a0_q, a0_s = slab.write_q4(reader.read_f32(f"{lp}.self_attn.q_proj.weight"))
                a1_q, a1_s = slab.write_q4(reader.read_f32(f"{lp}.self_attn.k_proj.weight"))
                a2_q, a2_s = slab.write_q4(reader.read_f32(f"{lp}.self_attn.v_proj.weight"))
                a3, a4 = slab.write_q4(reader.read_f32(f"{lp}.self_attn.o_proj.weight"))
                a5 = slab.write_f32(reader.read_f32(f"{lp}.self_attn.q_norm.weight"))
                a6 = slab.write_f32(reader.read_f32(f"{lp}.self_attn.k_norm.weight"))
                a7 = write_qsa_indexer_desc(slab, reader, lp)
                struct.pack_into("<QQQQQQQQQQQ", ld, 56, a0_q, a0_s, a1_q, a1_s, a2_q, a2_s, a3, a4, a5, a6, a7)

            mhc_norm = slab.write_f32(reader.read_f32(f"{lp}.mlp_hyper_connection.hc_norm.weight"))
            mhc_dn_q, mhc_dn_s = slab.write_q4(reader.read_f32(f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight"))
            mhc_up_q, mhc_up_s = slab.write_q4(reader.read_f32(f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight"))
            mhc_inj = slab.write_f32(reader.read_f32(f"{lp}.mlp_hyper_connection.block_inject_weight.weight"))
            struct.pack_into("<QQQQQQ", ld, 152, mhc_norm, mhc_dn_q, mhc_dn_s, mhc_up_q, mhc_up_s, mhc_inj)

            router = slab.write_f32(reader.read_f32(f"{lp}.mlp.gate.weight"))
            if not host_experts:
                gu_q, gu_s = slab.write_q4(reader.read_f32(f"{lp}.mlp.experts.gate_up_proj"))
                dn_q, dn_s = slab.write_q4(reader.read_f32(f"{lp}.mlp.experts.down_proj"))
            else:
                gu_q = gu_s = dn_q = dn_s = 0
            sh_g = reader.read_f32(f"{lp}.mlp.shared_expert.gate_proj.weight")
            sh_u = reader.read_f32(f"{lp}.mlp.shared_expert.up_proj.weight")
            sgu_q, sgu_s = slab.write_q4(np.concatenate([sh_g, sh_u], axis=0))
            sdn_q, sdn_s = slab.write_q4(reader.read_f32(f"{lp}.mlp.shared_expert.down_proj.weight"))
            sgate = slab.write_f32(reader.read_f32(f"{lp}.mlp.shared_expert_gate.weight").reshape(-1))
            struct.pack_into("<QQQQQQQQQQ", ld, 200, router, gu_q, gu_s, dn_q, dn_s, sgu_q, sgu_s, sdn_q, sdn_s, sgate)
            layer_descs.append(ld)

        off_ple_gpu = 0
        if PLE_IDX != 0xFFFFFFFF:
            pp = f"model.language_model.layers.{PLE_IDX}.ple"
            ple_k_q, ple_k_s = slab.write_q4(reader.read_f32(f"{pp}.key_proj.weight"))
            ple_v_q, ple_v_s = slab.write_q4(reader.read_f32(f"{pp}.value_proj.weight"))
            ple_nk = slab.write_f32(reader.read_f32(f"{pp}.norm_key.weight"))
            ple_nq = slab.write_f32(reader.read_f32(f"{pp}.norm_query.weight"))
            ple_nc = slab.write_f32(reader.read_f32(f"{pp}.norm_conv.weight"))
            ple_cv = slab.write_f32(reader.read_f32(f"{pp}.conv1d.weight").squeeze(1))
            off_ple_gpu = slab.write_bytes(
                struct.pack("<QQQQQQQQ", ple_k_q, ple_k_s, ple_v_q, ple_v_s, ple_nk, ple_nq, ple_nc, ple_cv)
            )

        fhc_norm = slab.write_f32(reader.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight"))
        fhc_dn_q, fhc_dn_s = slab.write_q4(reader.read_f32("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"))
        fhc_up_q, fhc_up_s = slab.write_q4(reader.read_f32("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"))
        off_final_hc = slab.write_bytes(struct.pack("<QQQQQ", fhc_norm, fhc_dn_q, fhc_dn_s, fhc_up_q, fhc_up_s))

        print("Exporting lm_head (Q4_0)...")
        lm_q, lm_s = slab.write_q4(reader.read_f32("lm_head.weight"))
        gpu_slab_bytes = slab.total_bytes()

        flags = 1 if host_experts else 0
        off_exp_slab = 0
        exp_slab_bytes = 0
        exp_bundle_bytes = 0
        if host_experts:
            _, _, _, _, exp_bundle_bytes = compute_expert_bundle_sizes(D, MOE_INTER)
            off_exp_slab = pad64_file(f)
            for L in range(N_LAYERS):
                lp = f"model.language_model.layers.{L}"
                print(f"Exporting host expert slab layer {L + 1}/{N_LAYERS}...")
                gu_q, gu_s, dn_q, dn_s = write_layer_expert_bundles_streaming(
                    f, off_exp_slab, reader, lp, N_EXPERTS, D, MOE_INTER
                )
                struct.pack_into("<QQQQ", layer_descs[L], 208, gu_q, gu_s, dn_q, dn_s)
            exp_slab_bytes = pad64_file(f) - off_exp_slab

        file_size = f.tell()

        f.seek(off_layer_desc)
        for ld in layer_descs:
            f.write(bytes(ld))

        hdr = bytearray(Q4_HDR_SIZE)
        struct.pack_into(
            "<4s24IffIQQQQQQQQQQ6IQQQ",
            hdr,
            0,
            Q4_MAGIC, Q4_VERSION, D, HC, HC_LR, N_LAYERS, FULL_INT,
            N_HEADS, N_KV_HEADS, HEAD_DIM, ROPE_DIM,
            LIN_KH, LIN_VH, LIN_HD, CONV_K,
            N_EXPERTS, TOP_K, MOE_INTER, SH_INTER, VOCAB,
            PLE_IDX, PLE_CONV_K, NGRAM_SIZE, EOS_ID, HT_MASK,
            RMS_EPS, ROPE_THETA, flags,
            off_tok, off_embed, off_gpu_slab, gpu_slab_bytes,
            off_layer_desc, off_final_hc, lm_q, lm_s, off_ple_gpu, file_size,
            IDX_NH, IDX_KVH, IDX_HD, IDX_BUDGET, IDX_COMP,
            0, off_exp_slab, exp_slab_bytes, exp_bundle_bytes,
        )
        f.seek(0)
        f.write(hdr)

    extra = f", EXP slab {exp_slab_bytes / 1e9:.2f} GB" if host_experts else ""
    print(f"Done in {time.time() - t0:.1f}s: {out_path} ({file_size / 1e9:.2f} GB, GPU slab {gpu_slab_bytes / 1e9:.2f} GB{extra})")


def run_cli(default_profile: str = "qwen4", default_host_experts: bool = False):
    ap = argparse.ArgumentParser(description="Export Hybrid MoE checkpoint to .asmbin v3 (Q4_0) + PLE table")
    ap.add_argument("--model-dir", help="Path to local HuggingFace model directory")
    ap.add_argument("--out", required=True, help="Output .asmbin path")
    ap.add_argument("--profile", choices=sorted(SYNTHETIC_PROFILES), default=default_profile,
                    help="Synthetic model profile when --synthetic is set")
    ap.add_argument("--host-experts", action="store_true",
                    help="Store routed experts in host EXP_SLAB (Q4F_HOST_EXPERTS=1) for dynamic caching")
    ap.add_argument("--resident-experts", action="store_true",
                    help="Force all routed experts into GPU_SLAB even for profiles defaulting to host cache")
    ap.add_argument("--max-layers", type=int, default=None,
                    help="Export only the first N layers (for fast real-weight validation)")
    ap.add_argument("--no-ple", action="store_true",
                    help="Skip exporting host .ple.bin and PLE GPU projection weights")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true", help="Generate tiny synthetic model for unit tests")
    mode.add_argument("--patch-indexer", action="store_true", help="Patch QSA indexer weights into existing .asmbin v3")
    mode.add_argument("--vision-only", action="store_true", help="Export only <out>.vision.bin")
    args = ap.parse_args()

    if args.synthetic:
        use_host = bool(args.host_experts) and not bool(args.resident_experts)
        export_synthetic(args.out, profile=args.profile, host_experts=use_host)
        return

    if not args.model_dir:
        ap.error("--model-dir is required unless --synthetic is set")

    if args.vision_only:
        export_vision(args.model_dir, args.out)
        return

    if args.patch_indexer:
        patch_indexer(args.model_dir, args.out)
        return

    use_host = False if args.resident_experts else (True if args.host_experts else default_host_experts)
    export_model(
        args.model_dir,
        args.out,
        host_experts=use_host,
        max_layers=args.max_layers,
        no_ple=bool(args.no_ple),
    )


if __name__ == "__main__":
    run_cli()
