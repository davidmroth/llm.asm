"""Bit-for-bit comparison of a reference GPU step against a candidate."""

from dataclasses import dataclass, field

import numpy as np

GUARD_BYTES = 256
GUARD_FILL = 0xA5
OUTPUT_FILL = 0xFF


class ExactMismatch(AssertionError):
    """A candidate produced different bytes or wrote outside its output."""


@dataclass(frozen=True)
class Step:
    """A kernel launch whose arguments name buffers or hold scalar values."""
    module: tuple
    kernel: str
    grid: tuple
    block: tuple
    args: tuple


@dataclass(frozen=True)
class Ref:
    name: str
    offset: int = 0


@dataclass
class Case:
    """Inputs, outputs and the two launch sequences under comparison."""
    name: str
    buffers: dict = field(default_factory=dict)
    outputs: list = field(default_factory=list)
    reference: list = field(default_factory=list)
    candidate: list = field(default_factory=list)
    scratch: list = field(default_factory=list)
    # Removes ordering that the reference itself leaves unspecified.
    canonical: object = None

    def input(self, name, values):
        self.buffers[name] = np.ascontiguousarray(values).tobytes()
        return Ref(name)

    def output(self, name, size):
        self.buffers[name] = bytes([OUTPUT_FILL]) * size
        self.outputs.append(name)
        return Ref(name)

    def state(self, name, values):
        self.outputs.append(name)
        return self.input(name, values)

    def dead_scratch(self, name, values):
        """Scratch the reference updates but nothing reads afterwards."""
        self.scratch.append(name)
        return self.input(name, values)


def find_difference(expected, actual):
    """Describe the first differing 32-bit word, or return None."""
    if expected == actual:
        return None
    if len(expected) != len(actual):
        return f"length {len(actual)} != {len(expected)}"
    left = np.frombuffer(expected, np.uint8)
    right = np.frombuffer(actual, np.uint8)
    differing = np.flatnonzero(left != right)
    start = int(differing[0]) & ~3
    return (f"{len(differing)} bytes differ; first at byte {start}: "
            f"expected {expected[start:start + 4].hex()} got {actual[start:start + 4].hex()}")


def require_identical(label, expected, actual):
    difference = find_difference(expected, actual)
    if difference:
        raise ExactMismatch(f"{label}: {difference}")


class Arena:
    """Device copies of a case's buffers, each followed by a guard band."""

    def __init__(self, device, case):
        self.device, self.case = device, case
        self.pointers = {}
        for name, data in case.buffers.items():
            pointer = device.allocate(len(data) + GUARD_BYTES)
            self.pointers[name] = pointer
            device.write(pointer, data + bytes([GUARD_FILL]) * GUARD_BYTES)

    def close(self):
        for pointer in self.pointers.values():
            self.device.free(pointer)

    def reset(self):
        for name in self.case.outputs + self.case.scratch:
            self.device.write(self.pointers[name], self.case.buffers[name])

    def bind(self, arg):
        if not isinstance(arg, Ref):
            return arg
        pointer = self.pointers[arg.name]
        return type(pointer)(pointer.value + arg.offset)

    def prepare(self, steps):
        return [self.device.prepare(self.device.kernel(self.device.load(*step.module), step.kernel),
                                    step.grid, step.block, [self.bind(arg) for arg in step.args])
                for step in steps]

    def run(self, steps):
        self.reset()
        for launch in self.prepare(steps):
            self.device.launch(launch)
        self.device.synchronize()
        return {name: self.read_output(name) for name in self.case.outputs}

    def read_output(self, name):
        size = len(self.case.buffers[name])
        data = self.device.read(self.pointers[name], size + GUARD_BYTES)
        require_identical(f"{self.case.name}/{name} guard", bytes([GUARD_FILL]) * GUARD_BYTES, data[size:])
        return data[:size]


def compare_case(device, case):
    """Run both sequences on identical inputs and require identical outputs."""
    arena = Arena(device, case)
    try:
        expected = arena.run(case.reference)
        actual = arena.run(case.candidate)
    finally:
        arena.close()
    if case.canonical:
        expected, actual = case.canonical(expected), case.canonical(actual)
    for name in case.outputs:
        require_identical(f"{case.name}/{name}", expected[name], actual[name])
    return expected


def time_case(device, case, copies=1, repeats=20):
    """Median microseconds for reference and candidate over rotated copies.

    Rotating through several copies keeps weights out of the L2 cache, as in
    the engine, where each layer reads different weights.
    """
    arenas = [Arena(device, case) for _ in range(copies)]
    try:
        sides = {side: [launch for arena in arenas for launch in arena.prepare(getattr(case, side))]
                 for side in ("reference", "candidate")}
        samples = {side: [] for side in sides}
        for launches in sides.values():
            device.time_us(launches, 2)
        for _ in range(5):
            for side, launches in sides.items():
                samples[side].append(device.time_us(launches, repeats) / copies)
        return {side: float(np.median(values)) for side, values in samples.items()}
    finally:
        for arena in arenas:
            arena.close()


PROFILES = ("normal", "wide", "tiny", "zeros", "ties")


def activations(rng, count, profile="normal", scale=1.0):
    """Deterministic inputs, including unusual magnitudes and signed zeros."""
    values = (rng.standard_normal(count) * scale).astype(np.float32)
    if profile == "normal":
        return values
    if profile == "wide":
        exponents = rng.integers(-20, 12, count)
        return np.ldexp(values, exponents).astype(np.float32)
    if profile == "tiny":
        return (values * np.float32(1e-30)).astype(np.float32)
    if profile == "zeros":
        signs = np.where(rng.integers(0, 2, count) == 0, 0.0, -0.0).astype(np.float32)
        return np.where(np.arange(count) % 64 < 32, signs, values).astype(np.float32)
    if profile == "ties":
        return (np.round(values * 2) / 2).astype(np.float32)
    raise ValueError(f"unknown input profile {profile}")


def q4_weights(rng, blocks, scale=0.01):
    """Random Q4_0 nibbles and FP16 scales."""
    nibbles = rng.integers(0, 256, blocks * 16, dtype=np.uint8)
    scales = (rng.uniform(0.2, 2.0, blocks) * scale).astype(np.float16)
    return nibbles, scales
