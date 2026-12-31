"""Runs reference launch sequences through the engine's launch router."""

import ctypes as ct
import struct

from exact_compare import Ref, Step

FAST_MODULE = ("rotary.ptx", "decode_fast.ptx")
FEATURES = ("local_state", "local_residual", "project", "mixer", "linear", "router",
            "shared", "attention", "argmax")
ALL = (1 << len(FEATURES)) - 1
PREFILL_MODULE = ("rotary.ptx", "prefill_fast.ptx")
PREFILL_FEATURES = ("scores", "project", "experts", "conv", "select", "attention")
PREFILL_ALL = (1 << len(PREFILL_FEATURES)) - 1
SPAN = 1 << 32
SINK = ct.CFUNCTYPE(None, ct.c_char_p, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32), ct.c_uint32,
                    ct.POINTER(ct.c_uint64))


def feature(name):
    return 1 << FEATURES.index(name)


def encode_scalar(value):
    if isinstance(value, ct.c_float):
        return struct.unpack("<I", struct.pack("<f", value.value))[0]
    return value.value


class RouterProbe:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.lib.probe_expect_inject.argtypes = [ct.c_uint64] * 3 + [ct.c_uint32] * 2
        self.sink = SINK(self._collect)

    def _address(self, ref):
        if ref.name not in self.names:
            self.names.append(ref.name)
        return (self.names.index(ref.name) + 1) * SPAN + ref.offset

    def _decode(self, value):
        index, offset = divmod(value, SPAN)
        return Ref(self.names[index - 1], offset) if index else ct.c_uint64(value)

    def _collect(self, name, grid, block, count, args):
        name = name.decode()
        module = self.modules.get(name, self.fast_module)
        self.routed.append(Step(module, name, tuple(grid[:3]), tuple(block[:3]),
                                tuple(self._decode(args[i]) for i in range(count))))

    def route(self, steps, features=ALL, inject=None, remote=False):
        """`inject` is the gemv_f32 step that closes a mixer, announced up front."""
        self._start(steps, FAST_MODULE)
        self.lib.probe_init(features, self.sink)
        if remote:
            self.lib.probe_set_remote()
        if inject:
            w, x, y, rows, columns = inject.args
            self.lib.probe_expect_inject(self._address(w), self._address(x), self._address(y),
                                         rows.value, columns.value)
        self._submit(self.lib.probe_submit, steps)
        self.lib.probe_flush()
        return self.routed

    def route_prefill(self, steps, features=PREFILL_ALL, remote=False):
        self._start(steps, PREFILL_MODULE)
        for step in steps:
            expected = self.lib.probe_prefill_arg_count(step.kernel.encode())
            if expected and expected != len(step.args):
                raise ValueError(f"{step.kernel} takes {expected} arguments, got {len(step.args)}")
        self.lib.probe_prefill_init(features, self.sink)
        if remote:
            self.lib.probe_prefill_set_remote()
        self._submit(self.lib.probe_prefill_submit, steps)
        return self.routed

    def _start(self, steps, fast_module):
        self.names, self.routed, self.fast_module = [], [], fast_module
        self.modules = {step.kernel: step.module for step in steps}

    def _submit(self, submit, steps):
        for step in steps:
            values = [self._address(a) if isinstance(a, Ref) else encode_scalar(a) for a in step.args]
            submit(step.kernel.encode(), (ct.c_uint32 * 3)(*(*step.grid, 1, 1)[:3]),
                   (ct.c_uint32 * 3)(*(*step.block, 1, 1)[:3]), len(values),
                   (ct.c_uint64 * len(values))(*values))
