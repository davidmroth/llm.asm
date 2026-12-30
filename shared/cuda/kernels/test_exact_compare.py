"""CPU tests for the bit-exact comparison harness."""

import ctypes as ct
import unittest

import numpy as np

from exact_compare import (PROFILES, Case, ExactMismatch, Ref, Step, activations, compare_case,
                           find_difference)


class FakeDevice:
    """Runs Python callables as kernels over byte-array allocations."""

    def __init__(self, kernels):
        self.kernels, self.memory, self.next = kernels, {}, 1 << 20

    def allocate(self, size):
        self.next += 1 << 20
        self.memory[self.next] = bytearray(size)
        return ct.c_uint64(self.next)

    def free(self, pointer):
        del self.memory[pointer.value]

    def write(self, pointer, data):
        self.memory[pointer.value][:len(data)] = data

    def read(self, pointer, size):
        return bytes(self.memory[pointer.value][:size])

    def load(self, *names):
        return names

    def kernel(self, module, name):
        return self.kernels[name]

    def prepare(self, kernel, grid, block, args):
        return kernel, [self.memory[arg.value] for arg in args]

    def launch(self, launch):
        launch[0](*launch[1])

    def synchronize(self):
        pass


def copy_first_word(source, target):
    target[:4] = source[:4]


def flip_low_bit(source, target):
    copy_first_word(source, target)
    target[0] ^= 1


def overrun(source, target):
    copy_first_word(source, target)
    target[4] = 0


def make_case(candidate):
    case = Case("copy")
    args = (case.input("x", np.ones(1, np.float32)), case.output("y", 4))
    case.reference = [Step(("m",), "copy", (1,), (1,), args)]
    case.candidate = [Step(("m",), candidate, (1,), (1,), args)]
    return case


class ExactCompare(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice(dict(copy=copy_first_word, flip=flip_low_bit, overrun=overrun))

    def test_identical_outputs_pass(self):
        self.assertEqual(compare_case(self.device, make_case("copy"))["y"], np.float32(1).tobytes())

    def test_one_bit_difference_fails(self):
        with self.assertRaisesRegex(ExactMismatch, "copy/y: 1 bytes differ; first at byte 0"):
            compare_case(self.device, make_case("flip"))

    def test_write_past_output_fails(self):
        with self.assertRaisesRegex(ExactMismatch, "copy/y guard"):
            compare_case(self.device, make_case("overrun"))

    def test_allocations_are_released_after_failure(self):
        with self.assertRaises(ExactMismatch):
            compare_case(self.device, make_case("flip"))
        self.assertEqual(self.device.memory, {})

    def test_signed_zeros_differ(self):
        self.assertIsNotNone(find_difference(np.float32(0).tobytes(), np.float32(-0.0).tobytes()))

    def test_state_starts_from_the_same_bytes_for_both_sides(self):
        case = Case("increment")
        case.state("s", np.zeros(1, np.uint8))
        step = Step(("m",), "inc", (1,), (1,), (Ref("s"),))
        case.reference = case.candidate = [step]

        def increment(state):
            state[0] += 1

        self.assertEqual(compare_case(FakeDevice(dict(inc=increment)), case)["s"], b"\x01")

    def test_every_profile_is_finite_and_repeatable(self):
        for profile in PROFILES:
            first = activations(np.random.default_rng(1), 128, profile)
            second = activations(np.random.default_rng(1), 128, profile)
            self.assertTrue(np.isfinite(first).all())
            self.assertEqual(first.tobytes(), second.tobytes())

    def test_unknown_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown input profile"):
            activations(np.random.default_rng(1), 4, "other")


if __name__ == "__main__":
    unittest.main()
