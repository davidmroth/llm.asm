"""Per-layer residual compare finds the first batched drift."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

CUDA_DIR = Path(__file__).resolve().parents[3] / "shared" / "cuda"
sys.path.insert(0, str(CUDA_DIR))

from compare_layer_residual import (
    STAGES,
    compare_directory,
    residual_name,
    router_name,
    write_residual,
    write_router,
)


def write_matching_dumps(root: Path, layers: int = 2) -> None:
    for step in (0, 13):
        for layer in range(layers):
            for kind in ("s", "b"):
                for stage in STAGES.keys() - {"R"}:
                    write_residual(root / residual_name(kind, step, layer, stage), layer, step, [1.0, 2.0])
                write_router(root / router_name(kind, step, layer), layer, step, [7, 9])


class LayerResidualTests(unittest.TestCase):
    def test_matching_layer_residuals_report_no_difference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_matching_dumps(root)
            text, ok = compare_directory(root, 2)
            self.assertTrue(ok)
            self.assertIn("first difference: none", text)

    def test_first_layer_residual_drift_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_matching_dumps(root)
            write_residual(root / residual_name("b", 13, 1, "A"), 1, 13, [1.0, 9.0])
            text, ok = compare_directory(root, 2)
            self.assertFalse(ok)
            self.assertIn("first difference: step 13 layer 1 after attention", text)

    def test_router_mismatch_is_reported_at_the_first_layer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_matching_dumps(root)
            write_router(root / router_name("b", 0, 0), 0, 0, [7, 8])
            text, ok = compare_directory(root, 2)
            self.assertFalse(ok)
            self.assertIn("first difference: step 0 layer 0 router", text)
