"""Build the same TE graph for the standalone runner and ClickHouse."""

import ctypes as c
from pathlib import Path

import numpy as np


class Expr:
    def __init__(self, graph, name):
        self.graph, self.name = graph, name

    def op(self, op, *args):
        def token(x):
            return x.name if isinstance(x, Expr) else str(float(x))

        expr = f"({op} {self.name} " + " ".join(map(token, args)) + ")"
        if op == "gather":
            expr = f"(gather {self.name} {args[0].name} 0)"
        return self.graph.bind(expr)

    def __add__(self, x):
        return self.op("add", x)

    def __mul__(self, x):
        return self.op("mul", x)

    def __neg__(self):
        return self * -1

    def __sub__(self, x):
        return self + (-x)

    def __rsub__(self, x):
        return -self + x

    def __truediv__(self, x):
        return self * (1 / x)

    def __rtruediv__(self, x):
        return self.op("reciprocal") * x

    def at(self, index):
        return self.op("gather", index)

    def positive(self):
        return self.op("max", 0)

    __radd__ = __add__
    __rmul__ = __mul__

    def power(self, exponent):
        # Binary fractional exponent via nested square roots. Includes x=0.
        bits = round(exponent * (1 << 26))
        assert 0 < bits < (1 << 26)
        first = (bits & -bits).bit_length() - 1
        value = self.op("sqrt")
        for bit in range(first + 1, 26):
            if (bits >> bit) & 1:
                value = value * self
            value = value.op("sqrt")
        return value


class Graph:
    def __init__(self, fields, maps):
        self.fields, self.maps = fields.split(), maps.split()
        self.bindings = {}

    def inputs(self):
        return [Expr(self, k) for k in self.fields + self.maps]

    def bind(self, expr):
        name = self.bindings.setdefault(expr, f"a{len(self.bindings)}")
        return Expr(self, name)

    def finish(self, outputs):
        self.outputs = list(outputs)
        inputs = [f"(per_row {k} Float32)" for k in self.fields]
        inputs += [f"(per_row {k} UInt32)" for k in self.maps]
        bindings = [f"({v} {k})" for k, v in self.bindings.items()]
        result = " ".join(x.name for x in outputs.values())
        self.source = (
            "(graph "
            + "\n".join(inputs)
            + "\n(let* ("
            + "\n".join(bindings)
            + f") (output {result})))"
        )
        return self


class Runner:
    def __init__(self, graph, state, gpu=False, *, constants=()):
        self.gpu = gpu
        self.graph = graph
        self.lib = c.CDLL(str(Path("bridge.so").resolve()))
        self.lib.te_model_release.restype = None
        self.lib.te_tensor_release.restype = None
        self.lib.load_weather_graph.restype = c.c_void_p
        self.error = c.create_string_buffer(256)
        self.peak = (c.c_uint64 * 2)()
        # te_model_load borrows shared inputs until release.
        self.maps = maps = [state[k] for k in graph.maps]
        self.shape = maps[0].shape
        for a in maps:
            if (
                a.shape != self.shape
                or a.dtype != np.uint32
                or not a.flags.c_contiguous
                or not a.flags.aligned
            ):
                raise ValueError("invalid neighbor map")
        source = graph.source
        self.fields = [k for k in graph.fields if k not in constants]
        self.constants = []
        for k in graph.fields:
            if k in constants:
                self.check_field(state[k])
                self.constants.append(state[k])
                source = source.replace(
                    f"(per_row {k} Float32)", f"(shared {k} Float32)"
                )
        for name in graph.maps:
            source = source.replace(
                f"(per_row {name} UInt32)", f"(shared {name} UInt32)"
            )
        shared = self.constants + maps
        data = (c.c_void_p * len(shared))(*(a.ctypes.data for a in shared))
        self.model = c.c_void_p(
            self.lib.load_weather_graph(
                source.encode(),
                gpu,
                c.c_uint64(maps[0].size),
                len(self.constants),
                len(maps),
                data,
                self.error,
            )
        )
        if not self.model:
            raise RuntimeError(self.error.value)

    def close(self):
        if self.model:
            self.lib.te_model_release(self.model)
            self.model = None

    def check_field(self, a):
        if (
            a.shape != self.shape
            or a.dtype != np.float32
            or not a.flags.c_contiguous
            or not a.flags.aligned
        ):
            raise ValueError("invalid Float32 field")

    def resident(self, state, read=None):
        if not self.model or not self.gpu:
            raise RuntimeError("requires an open GPU model")
        args = [state[k] for k in self.fields]
        inputs = (c.c_void_p * len(args))(*(a.ptr for a in args))
        outputs = (c.c_void_p * len(self.graph.outputs))()
        dst = np.empty(self.shape, dtype=np.float32) if read is not None else None
        if self.lib.resident_step_with_read(
            self.model,
            len(args),
            len(outputs),
            inputs,
            outputs,
            read.ptr if read is not None else None,
            c.c_void_p(dst.ctypes.data) if dst is not None else None,
            c.c_uint64(dst.nbytes if dst is not None else 0),
            self.peak,
            self.error,
        ):
            raise RuntimeError(self.error.value)
        if read is not None:
            read.host = dst
        result = {k: Field(self, ptr) for k, ptr in zip(self.graph.outputs, outputs)}
        if not self.peak[1]:
            raise RuntimeError("GPU fallback")
        return result

    def __call__(self, state):
        graph = self.graph
        args = [state[k] for k in self.fields]
        for a in args:
            self.check_field(a)
        if not self.model:
            raise RuntimeError("runner closed")
        outputs = [np.empty_like(args[0]) for _ in graph.outputs]

        def ptrs(arrays):
            return (c.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))

        if self.lib.step(
            self.model,
            c.c_uint64(args[0].size),
            len(args),
            len(outputs),
            ptrs(args),
            ptrs(outputs),
            self.peak,
            self.error,
        ):
            raise RuntimeError(self.error.value)
        if self.gpu and not self.peak[1]:
            raise RuntimeError("GPU fallback")
        return dict(zip(graph.outputs, outputs))


class Field:
    # Immutable opaque tensor. A step's base state and its first RK inputs
    # can share the same handle. The last Python owner releases it.
    def __init__(self, runner, ptr):
        self.runner = runner
        self.ptr = c.c_void_p(ptr)
        self.host = None

    @classmethod
    def create(cls, runner, array):
        runner.check_field(array)
        ptr = c.c_void_p()
        if runner.lib.field(
            c.c_uint64(array.size),
            c.c_void_p(array.ctypes.data),
            c.byref(ptr),
            runner.error,
        ):
            raise RuntimeError(runner.error.value)
        return cls(runner, ptr.value)

    def read(self):
        if self.host is None:
            a = np.empty(self.runner.shape, dtype=np.float32)
            if self.runner.lib.te_tensor_read(
                self.ptr,
                c.c_void_p(a.ctypes.data),
                c.c_uint64(a.nbytes),
                self.runner.error,
            ):
                raise RuntimeError(self.runner.error.value)
            self.host = a
        return self.host

    def __del__(self):
        self.runner.lib.te_tensor_release(self.ptr)
