"""Run the engine's sparse selection kernels on an idle sm_86 CUDA host."""

import ctypes as ct
import unittest

from cuda_harness import Device, checked


class SparseSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = Device()
        cls.addClassCleanup(cls.device.close)
        cls.cuda = cls.device.cuda
        cls.module = cls.device.load("rotary.ptx", "attention.ptx")

    def upload(self, values):
        size = ct.c_size_t(ct.sizeof(values))
        ptr = self.device.allocate(size.value)
        self.addCleanup(self.device.free, ptr)
        checked(self.cuda.cuMemcpyHtoD_v2, ptr, ct.byref(values), size)
        return ptr

    def select(self, name, scores, budget, threads=256):
        kernel = self.device.kernel(self.module, name)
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
        self.device.launch(self.device.prepare(kernel, (1,), (threads,), args))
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
