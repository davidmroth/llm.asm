"""CPU tests for the prefill comparison cases."""

import unittest

import numpy as np

from exact_compare import ExactMismatch, Ref
from expert_routes import LOADS, canonical_grouping, choose_experts, group_routes, task_table
from prefill_cases import CASES, FULL, SOURCE_VALUES, build_case, bulk_values


class PassThrough:
    def route_prefill(self, steps, features, remote):
        return list(steps)


def grouping_outputs(ids, weights, topk, experts, shuffle=None):
    routes = group_routes(ids, weights, topk, experts)
    order = np.arange(len(ids))
    if shuffle is not None:
        order = np.lexsort((shuffle.random(len(ids)), ids[routes.origin]))
    return {"tasks": routes.tasks.tobytes(), "origin": routes.origin[order].tobytes(),
            "tokens": routes.tokens[order].tobytes(), "weights": routes.weights[order].tobytes()}


class ExpertRoutes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.ids = choose_experts(self.rng, 200, 10, 64, "uneven")
        self.weights = self.rng.random(len(self.ids)).astype(np.float32)

    def outputs(self, shuffle=None):
        return grouping_outputs(self.ids, self.weights, 10, 64, shuffle)

    def test_each_token_picks_distinct_experts(self):
        for load in LOADS:
            ids = choose_experts(self.rng, 50, 10, 64, load).reshape(50, 10)
            self.assertTrue(all(len(set(row)) == 10 for row in ids.tolist()))

    def test_uneven_load_is_more_skewed_than_even(self):
        peak = {load: np.bincount(choose_experts(self.rng, 500, 10, 64, load)).max() for load in LOADS}
        self.assertGreater(peak["uneven"], 2 * peak["even"])
        self.assertEqual(peak["crowded"], 500)

    def test_unknown_load_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown expert load"):
            choose_experts(self.rng, 4, 2, 8, "other")

    def test_task_table_splits_each_expert_into_tiles(self):
        tasks, tiles = task_table(np.array([2] * 40 + [0] * 3, np.uint32), 4)
        self.assertEqual(tiles, 3)
        self.assertEqual(tasks.tolist(), [[3, 0, 0, 0], [0, 0, 3, 0], [2, 3, 43, 0], [2, 35, 43, 0]])

    def test_order_inside_an_expert_is_ignored(self):
        plain, shuffled = self.outputs(), self.outputs(self.rng)
        self.assertNotEqual(plain["origin"], shuffled["origin"])
        self.assertEqual(canonical_grouping(plain, 10), canonical_grouping(shuffled, 10))

    def test_misplaced_weight_is_kept_visible(self):
        plain = self.outputs()
        wrong = {**plain, "weights": self.weights.tobytes()}
        self.assertNotEqual(canonical_grouping(plain, 10), canonical_grouping(wrong, 10))

    def test_duplicated_assignment_is_rejected(self):
        outputs = {**self.outputs(), "origin": np.zeros(len(self.ids), np.uint32).tobytes()}
        with self.assertRaisesRegex(ExactMismatch, "not a permutation"):
            canonical_grouping(outputs, 10)

    def test_wrong_token_is_rejected(self):
        outputs = {**self.outputs(), "tokens": np.zeros(len(self.ids), np.uint32).tobytes()}
        with self.assertRaisesRegex(ExactMismatch, "does not match"):
            canonical_grouping(outputs, 10)


class PrefillCases(unittest.TestCase):
    def test_every_case_builds_with_bound_buffers(self):
        for name, spec in CASES.items():
            case = build_case(name, "normal", spec.lengths[1], PassThrough(), 0)
            refs = {a.name for step in case.reference for a in step.args if isinstance(a, Ref)}
            self.assertTrue(case.outputs, name)
            self.assertLessEqual(refs, set(case.buffers), name)
            self.assertLessEqual(set(case.outputs), refs, name)

    def test_cases_cover_odd_and_full_lengths(self):
        lengths = {n for spec in CASES.values() for n in (*spec.lengths, spec.full)}
        self.assertIn(FULL, lengths)
        self.assertTrue(any(n % 32 for n in lengths))

    def test_bulk_values_have_the_requested_length_and_vary(self):
        values = bulk_values(np.random.default_rng(1), 2 * SOURCE_VALUES + 5)
        self.assertEqual(len(values), 2 * SOURCE_VALUES + 5)
        self.assertFalse(np.array_equal(values[:64], values[SOURCE_VALUES - 37:SOURCE_VALUES + 27]))

    def test_bucket_case_compares_canonical_order(self):
        case = build_case("bucket_even", "normal", 7, PassThrough(), 0)
        self.assertIs(case.canonical.func, canonical_grouping)


if __name__ == "__main__":
    unittest.main()
