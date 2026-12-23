"""Run the engine's sparse selection kernels on an idle sm_86 CUDA host."""

import ctypes as ct
from pathlib import Path
import unittest


def checked(function, *args):
    status = function(*args)
    if status:
        raise AssertionError(f"{function.__name__} returned CUDA status {status}")


class SparseSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuda = ct.CDLL("libcuda.so.1")
        checked(cls.cuda.cuInit, 0)
        context = ct.c_void_p()
        checked(cls.cuda.cuCtxCreate_v2, ct.byref(context), 0, 0)
        cls.addClassCleanup(checked, cls.cuda.cuCtxDestroy_v2, context)
        directory = Path(__file__).parent
        ptx = (directory / "rotary.ptx").read_bytes() + (directory / "attention.ptx").read_bytes()
        cls.module = ct.c_void_p()
        checked(cls.cuda.cuModuleLoadData, ct.byref(cls.module), ptx)

    def upload(self, values):
        ptr = ct.c_uint64()
        size = ct.c_size_t(ct.sizeof(values))
        checked(self.cuda.cuMemAlloc_v2, ct.byref(ptr), size)
        self.addCleanup(checked, self.cuda.cuMemFree_v2, ptr)
        checked(self.cuda.cuMemcpyHtoD_v2, ptr, ct.byref(values), size)
        return ptr

    def select(self, name, scores, budget, threads=256):
        kernel = ct.c_void_p()
        checked(self.cuda.cuModuleGetFunction, ct.byref(kernel), self.module, name.encode())
        output = (ct.c_uint32 * (budget + 1))(*([0xffffffff] * (budget + 1)))
        groups = len(scores)
        src = self.upload((ct.c_float * groups)(*scores))
        dst = self.upload(output)
        pos = ct.c_uint32(groups * 4 - 1)
        if name == "qsa_topk_groups":
            args = [src, dst, self.upload(pos), ct.c_uint32(budget)]
        else:
            if name == "qsa_topk_blocks":
                pos.value += 1
            args = [src, dst, pos, ct.c_uint32(1), ct.c_uint32(budget), ct.c_uint32(groups)]
        params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        checked(self.cuda.cuLaunchKernel, kernel, 1, 1, 1, threads, 1, 1, 0, None, params, None)
        checked(self.cuda.cuMemcpyDtoH_v2, ct.byref(output), dst, ct.c_size_t(ct.sizeof(output)))
        self.assertEqual(output[budget], 0xffffffff)
        return output[:budget]

    def test_threshold_ties_favor_earlier_groups_across_tiles(self):
        scores = [(i * 37) % 11 for i in range(1023)]
        expected = sorted(sorted(range(len(scores)), key=lambda i: -scores[i])[:512])
        for kernel in ("qsa_topk_groups", "qsa_topk_groups_subbatch", "qsa_topk_blocks"):
            with self.subTest(kernel=kernel):
                self.assertEqual(self.select(kernel, scores, 512), expected)

    def test_all_equal_scores_keep_context_order(self):
        for threads in (256, 1024):
            with self.subTest(threads=threads):
                self.assertEqual(self.select("qsa_topk_groups", [0] * 1100, 513, threads),
                                 list(range(513)))

    def test_stronger_late_scores_displace_early_ties(self):
        scores = [-1] * 513 + [5, 3, 4]
        self.assertEqual(self.select("qsa_topk_blocks", scores, 4), [0, 513, 514, 515])


if __name__ == "__main__":
    unittest.main()
