import unittest

from worker_prefill_exact_compare import ExactMismatch, compare_prefill, worker_env


class WorkerPrefillExactCompareTest(unittest.TestCase):
    def test_gpu_experts_only_sets_the_cpu_path_off(self):
        env = worker_env(True)
        self.assertEqual(env["ASM_GPU_EXPERTS_ONLY"], "1")

    def test_normal_path_does_not_force_gpu_experts_only(self):
        env = worker_env(False)
        self.assertNotIn("ASM_GPU_EXPERTS_ONLY", env)

    def test_rejects_different_prefill_continuation_ids(self):
        reference = [{"length": 4096, "cached": 0, "output": [1, 2, 3]}]
        candidate = [{"length": 4096, "cached": 0, "output": [1, 2, 4]}]
        with self.assertRaisesRegex(ExactMismatch, "continuation differs"):
            compare_prefill(reference, candidate)

    def test_matching_continuation_and_cache_pass(self):
        row = {"length": 4096, "cached": 0, "output": [7, 8]}
        compare_prefill([row], [dict(row)])


if __name__ == "__main__":
    unittest.main()
