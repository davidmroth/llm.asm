"""Minimal CUDA driver bindings shared by the standalone kernel tests."""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

KERNEL_DIR = Path(__file__).parent


class CudaError(AssertionError):
    """A CUDA driver call failed."""


def checked(function, *args):
    status = function(*args)
    if status:
        raise CudaError(f"{function.__name__} returned CUDA status {status}")


def read_ptx(*names):
    return b"".join((KERNEL_DIR / name).read_bytes() for name in names) + b"\x00"


def u32(value):
    return ct.c_uint32(value)


def f32(value):
    return ct.c_float(value)


def null_pointer():
    return ct.c_uint64(0)


@dataclass(frozen=True)
class Launch:
    """One prepared kernel launch. Keeps its argument storage alive."""
    kernel: ct.c_void_p
    grid: tuple
    block: tuple
    args: tuple
    params: ct.Array


class Device:
    """One CUDA context with allocations, modules and timed launches."""

    def __init__(self, ordinal=0):
        self.cuda = ct.CDLL("libcuda.so.1")
        checked(self.cuda.cuInit, 0)
        self.context = ct.c_void_p()
        checked(self.cuda.cuCtxCreate_v2, ct.byref(self.context), 0, ordinal)
        self.modules = {}
        self.kernels = {}

    def close(self):
        checked(self.cuda.cuCtxDestroy_v2, self.context)

    def load(self, *names):
        if names not in self.modules:
            module = ct.c_void_p()
            checked(self.cuda.cuModuleLoadData, ct.byref(module), read_ptx(*names))
            self.modules[names] = module
        return self.modules[names]

    def kernel(self, module, name):
        key = (module.value, name)
        if key not in self.kernels:
            handle = ct.c_void_p()
            checked(self.cuda.cuModuleGetFunction, ct.byref(handle), module, name.encode())
            self.kernels[key] = handle
        return self.kernels[key]

    def allocate(self, size):
        pointer = ct.c_uint64()
        checked(self.cuda.cuMemAlloc_v2, ct.byref(pointer), ct.c_size_t(size))
        return pointer

    def free(self, pointer):
        checked(self.cuda.cuMemFree_v2, pointer)

    def write(self, pointer, data):
        checked(self.cuda.cuMemcpyHtoD_v2, pointer, data, ct.c_size_t(len(data)))

    def read(self, pointer, size):
        buffer = ct.create_string_buffer(size)
        checked(self.cuda.cuMemcpyDtoH_v2, buffer, pointer, ct.c_size_t(size))
        return buffer.raw

    @staticmethod
    def prepare(kernel, grid, block, args):
        args = tuple(args)
        params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        return Launch(kernel, (*grid, 1, 1)[:3], (*block, 1, 1)[:3], args, params)

    def launch(self, launch):
        checked(self.cuda.cuLaunchKernel, launch.kernel, *launch.grid, *launch.block,
                0, None, launch.params, None)

    def synchronize(self):
        checked(self.cuda.cuCtxSynchronize)

    def time_us(self, launches, repeats):
        """Average microseconds for one run through `launches`."""
        begin, end, elapsed = ct.c_void_p(), ct.c_void_p(), ct.c_float()
        for event in (begin, end):
            checked(self.cuda.cuEventCreate, ct.byref(event), 0)
        checked(self.cuda.cuEventRecord, begin, None)
        for _ in range(repeats):
            for launch in launches:
                self.launch(launch)
        checked(self.cuda.cuEventRecord, end, None)
        checked(self.cuda.cuEventSynchronize, end)
        checked(self.cuda.cuEventElapsedTime, ct.byref(elapsed), begin, end)
        for event in (begin, end):
            checked(self.cuda.cuEventDestroy_v2, event)
        return elapsed.value * 1000 / repeats
