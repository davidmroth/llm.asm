#!/usr/bin/env python3
"""
export_flash_next.py — Streaming Qwen3.8-Flash-Next safetensors -> .asmbin v3 (Q4_0) + PLE table.

Thin CLI wrapper over shared/cuda/export_hybrid_moe.py matching shared/cuda/model_format.inc.
"""

import os
import sys

SHARED_CUDA = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "shared", "cuda"))
if SHARED_CUDA not in sys.path:
    sys.path.insert(0, SHARED_CUDA)

from export_hybrid_moe import (  # noqa: E402, F401
    SafetensorsReader,
    quantize_q4_0_split,
    run_cli,
)

if __name__ == "__main__":
    run_cli(default_profile="flash-next", default_host_experts=True)
