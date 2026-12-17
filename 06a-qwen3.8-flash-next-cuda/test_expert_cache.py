#!/usr/bin/env python3
"""
test_expert_cache.py — Phase 5 verification for EXPERT_HOST_CACHED (NVMe/RAM mmap + VRAM LRU cache).
Keep this process free of CUDA contexts so spawned GPU binaries have maximum free VRAM.
"""

import os
import re
import struct
import subprocess
import sys
import tempfile

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SHARED_CUDA = os.path.normpath(os.path.join(THIS_DIR, "..", "shared", "cuda"))
if SHARED_CUDA not in sys.path:
    sys.path.insert(0, SHARED_CUDA)

from export_hybrid_moe import export_model, export_synthetic  # noqa: E402


def parse_header(path: str) -> dict:
    with open(path, "rb") as f:
        hdr = f.read(256)
    vals = struct.unpack_from("<4s24IffIQQQQQQQQQQ6IQQQ", hdr, 0)
    return {
        "magic": vals[0],
        "version": vals[1],
        "n_layers": vals[5],
        "n_experts": vals[15],
        "flags": vals[27],
        "gpu_slab_bytes": vals[31],
        "off_exp_slab": vals[44],
        "exp_slab_bytes": vals[45],
        "exp_bundle_bytes": vals[46],
    }


def extract_decode_ids(text: str) -> str:
    m = re.search(r"Generated token IDs:\s*([0-9 ]+)", text)
    assert m, f"Missing Generated token IDs in output:\n{text}"
    return m.group(1).strip()


def run_prefill_bytes(gpu_bin: str, args: list[str]) -> tuple[bytes, str]:
    res = subprocess.run(
        [gpu_bin] + args,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, timeout=180
    )
    toks = res.stdout.split(b"ms)\n", 1)[1].split(b"\nDecode speed:")[0]
    return toks, res.stdout.decode("utf-8", errors="replace")


def make_worker_request(prompts: list[bytes], max_tokens: int = 8) -> bytes:
    buf = bytearray()
    for p in prompts:
        buf += struct.pack("<I", max_tokens)
        buf += struct.pack("<I", len(p)) + p
        buf += struct.pack("<I", 0)
        # One prefill grant for these short prompts, then decode and end the request.
        buf += struct.pack("<I", 1) * (max_tokens + 1)
        buf += struct.pack("<I", 0)
    return bytes(buf)


def test_synthetic_resident_vs_cached():
    gpu_bin = os.path.join(THIS_DIR, "build", "flash-next-gpu")
    worker_bin = os.path.join(THIS_DIR, "build", "flash-next-worker")
    assert os.path.exists(gpu_bin) and os.path.exists(worker_bin), "Build flash-next binaries first"

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        res_bin = os.path.join(tmp, "resident.asmbin")
        host_bin = os.path.join(tmp, "cached.asmbin")
        export_synthetic(res_bin, profile="flash-next", host_experts=False)
        export_synthetic(host_bin, profile="flash-next", host_experts=True)

        rh = parse_header(res_bin)
        hh = parse_header(host_bin)
        assert rh["flags"] == 0 and rh["off_exp_slab"] == 0
        assert hh["flags"] == 1 and hh["off_exp_slab"] > 0
        assert hh["gpu_slab_bytes"] < 20_000_000, f"Unexpectedly large permanent slab: {hh['gpu_slab_bytes']}"
        assert hh["exp_slab_bytes"] >= hh["n_layers"] * hh["n_experts"] * hh["exp_bundle_bytes"]
        print(
            f"  [PASS] header & split slab ({hh['gpu_slab_bytes'] / 1e6:.2f} MB VRAM slab, "
            f"{hh['exp_slab_bytes'] / 1e6:.2f} MB host EXP_SLAB)"
        )

        # 1. Decode parity: resident vs host-cached (auto & constrained 16-slot LRU)
        d_res = subprocess.run(
            [gpu_bin, "-m", res_bin, "--ple", res_bin + ".ple.bin", "-c", "2048", "-n", "20"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", check=True, timeout=60
        )
        d_auto = subprocess.run(
            [gpu_bin, "-m", host_bin, "--ple", host_bin + ".ple.bin", "-c", "2048", "-n", "20"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", check=True, timeout=60
        )
        d_evict = subprocess.run(
            [gpu_bin, "-m", host_bin, "--ple", host_bin + ".ple.bin", "-c", "2048", "--expert-cache-mb", "1", "-n", "20"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", check=True, timeout=60
        )
        ids_res = extract_decode_ids(d_res.stdout)
        ids_auto = extract_decode_ids(d_auto.stdout)
        ids_evict = extract_decode_ids(d_evict.stdout)
        assert ids_res == ids_auto == ids_evict, f"Decode ID mismatch:\n res={ids_res}\n auto={ids_auto}\n evict={ids_evict}"
        assert "Expert cache: 16/2048 experts" in d_evict.stdout, f"Expected 16-slot banner:\n{d_evict.stdout}"
        assert "Expert hits :" in d_evict.stdout, f"Missing hit stats:\n{d_evict.stdout}"
        print(f"  [PASS] decode parity (resident == cached == 16-slot LRU eviction): {ids_res[:48]}...")

        # 2. Batched Tensor Core prefill parity (resident == auto cached == 16-slot multi-wave;
        #    and reference prefill resident == 16-slot multi-wave)
        pf_res, _ = run_prefill_bytes(
            gpu_bin, ["-m", res_bin, "--ple", res_bin + ".ple.bin", "-c", "2048", "--bench-prefill", "140", "-n", "10"]
        )
        pf_auto, out_auto = run_prefill_bytes(
            gpu_bin, ["-m", host_bin, "--ple", host_bin + ".ple.bin", "-c", "2048", "--bench-prefill", "140", "-n", "10"]
        )
        pf_wave, out_wave = run_prefill_bytes(
            gpu_bin, ["-m", host_bin, "--ple", host_bin + ".ple.bin", "-c", "2048", "--expert-cache-mb", "1", "--bench-prefill", "140", "-n", "10"]
        )
        pf_ref_res, _ = run_prefill_bytes(
            gpu_bin, ["-m", res_bin, "--ple", res_bin + ".ple.bin", "-c", "2048", "--bench-prefill", "140", "--reference-prefill", "-n", "10"]
        )
        pf_ref_wave, _ = run_prefill_bytes(
            gpu_bin, ["-m", host_bin, "--ple", host_bin + ".ple.bin", "-c", "2048", "--expert-cache-mb", "1", "--bench-prefill", "140", "--reference-prefill", "-n", "10"]
        )
        assert pf_res == pf_auto == pf_wave, (
            f"TC prefill parity mismatch!\n  res ={pf_res!r}\n  auto={pf_auto!r}\n  wave={pf_wave!r}"
        )
        assert pf_ref_res == pf_ref_wave, (
            f"Reference prefill parity mismatch!\n  ref_res ={pf_ref_res!r}\n  ref_wave={pf_ref_wave!r}"
        )
        assert pf_res[:1] == pf_ref_wave[:1], f"First prefill token mismatch: TC={pf_res[:1]!r} vs ref={pf_ref_wave[:1]!r}"
        assert "Expert cache: 16/2048 experts" in out_wave and "Expert hits :" in out_wave
        assert "Expert cache:" in out_auto
        print("  [PASS] batched prefill parity (resident == cached == 16-slot multi-wave; ref_res == ref_16slot)")

        # 3. Worker Q4W4 multi-request parity (verifies reset + warm expert cache reuse across prompts)
        req = make_worker_request([b"Hello", b"World!"], max_tokens=8)
        w_res = subprocess.run(
            [worker_bin, res_bin, res_bin + ".ple.bin"],
            input=req, stdout=subprocess.PIPE, check=True, timeout=60
        )
        w_host = subprocess.run(
            [worker_bin, host_bin, host_bin + ".ple.bin"],
            input=req, stdout=subprocess.PIPE, check=True, timeout=60
        )
        assert w_res.stdout[:4] == b"Q4W4" and w_res.stdout == w_host.stdout, "Worker Q4W4 output mismatch between resident and host-cached!"
        if "--dual-gpu" in sys.argv:
            dual, log = run_prefill_bytes(gpu_bin, [
                "--dual-gpu", "-m", host_bin, "--ple", host_bin + ".ple.bin",
                "-c", "4096", "--expert-cache-mb", "1", "--bench-prefill", "140", "-n", "10",
            ])
            assert "GPU 1 starts at layer 2" in log and "32/2048 experts" in log
            assert re.search(r"Chunk size\s*:\s*4096\b", log)
            assert dual == pf_wave
            worker = subprocess.run(
                [worker_bin, host_bin, host_bin + ".ple.bin", "--dual-gpu"],
                input=req, stdout=subprocess.PIPE, check=True, timeout=60,
            )
            assert worker.stdout == w_res.stdout
        print(f"  [PASS] worker Q4W4 2-request parity ({len(w_host.stdout)} bytes)")


def test_real_flash_next_4layer_over_vram():
    model_dir = os.path.expanduser("~/models/Qwen3.8-Flash-Next")
    if not os.path.exists(os.path.join(model_dir, "model.safetensors.index.json")):
        print("  [SKIP] Real Qwen3.8-Flash-Next checkpoint not present")
        return

    gpu_bin = os.path.join(THIS_DIR, "build", "flash-next-gpu")
    nvme_parent = "/var/tmp" if os.path.isdir("/var/tmp") else None
    with tempfile.TemporaryDirectory(dir=nvme_parent, prefix="fn_real4l_") as tmp:
        real_bin = os.path.join(tmp, "real_4l_host.asmbin")
        print("  Exporting real 4-layer Qwen3.8-Flash-Next (host-cached EXP_SLAB) onto NVMe...")
        export_model(model_dir, real_bin, host_experts=True, max_layers=4, no_ple=True)

        hh = parse_header(real_bin)
        assert hh["flags"] == 1 and hh["n_layers"] == 4 and hh["n_experts"] == 512
        print(
            f"  [INFO] real 4L: GPU_SLAB={hh['gpu_slab_bytes'] / 1e6:.1f} MB, "
            f"EXP_SLAB={hh['exp_slab_bytes'] / 1e9:.2f} GB ({hh['exp_bundle_bytes']} B/expert)"
        )

        # Prefill TC multi-wave (48 MB) == larger cache (96 MB) + reference check over real D=2560 weights
        pf_tc48, tc_out = run_prefill_bytes(
            gpu_bin, ["-m", real_bin, "-c", "256", "--expert-cache-mb", "48", "--bench-prefill", "64", "-n", "6"]
        )
        pf_tc96, _ = run_prefill_bytes(
            gpu_bin, ["-m", real_bin, "-c", "256", "--expert-cache-mb", "96", "--bench-prefill", "64", "-n", "6"]
        )
        pf_ref, _ = run_prefill_bytes(
            gpu_bin, ["-m", real_bin, "-c", "256", "--expert-cache-mb", "48", "--bench-prefill", "64", "--reference-prefill", "-n", "6"]
        )
        assert pf_tc48 == pf_tc96, f"Real 4L cache size mismatch: 48MB={pf_tc48!r} != 96MB={pf_tc96!r}"
        if "--dual-gpu" in sys.argv:
            dual, _ = run_prefill_bytes(gpu_bin, [
                "--dual-gpu", "-m", real_bin, "-c", "256", "--expert-cache-mb", "48",
                "--bench-prefill", "64", "-n", "6",
            ])
            assert dual == pf_tc48, f"Dual GPU mismatch: {dual!r} vs {pf_tc48!r}"
        assert pf_tc48[:1] == pf_ref[:1], f"Real 4L TC vs ref first token mismatch: {pf_tc48!r} vs {pf_ref!r}"
        for line in tc_out.splitlines():
            if line.startswith(("Chunk size", "Expert ", "Prefill ", "Decode speed")):
                print(f"    {line}")
        print("  [PASS] real 4L Flash-Next Tensor Core prefill parity (48 MiB == 96 MiB, ref token0 match)")

        dec = subprocess.run(
            [gpu_bin, "-m", real_bin, "-c", "256", "--expert-cache-mb", "48", "-p", "The capital of France is", "-n", "8", "--raw"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", check=True, timeout=180
        )
        assert "Expert cache:" in dec.stdout and "Expert hits :" in dec.stdout
        print("  [PASS] real 4L Flash-Next prompt decode over host-backed EXP_SLAB")


if __name__ == "__main__":
    print("=== Running Phase 5 Host-Backed Expert Cache Tests ===")
    test_synthetic_resident_vs_cached()
    test_real_flash_next_4layer_over_vram()
    print("=== ALL PHASE 5 EXPERT CACHE TESTS PASSED! ===")
