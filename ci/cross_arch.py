"""Compare two little-endian CPU reports from the same revision."""
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

FORMATS = dict(Int8="b", UInt8="B", Int16="h", UInt16="H", Int32="i",
               UInt32="I", Int64="q", UInt64="Q", Float32="f", Float64="d")
TOL = {"Float32": 1e-5, "Float64": 1e-12}
OPS = set("""scalar matmul conv2d scatter scatter_add exp sqrt reciprocal abs add sub mul max min less equal keep
sum_partial reduce_sum reduce_max reduce_min reduce_prod cumulative_sum cumulative_max
cumulative_min softmax concat slice reshape transpose gather dequantize convert
top_k_values top_k_indices contains""".split())


def unpack(dtype, raw):
    return [x for x, in struct.iter_unpack("<" + FORMATS[dtype], bytes.fromhex(raw))]


def integer_reference(op, dtype, raw):
    """Two independent 2x2 matrices. Clamp only after unbounded arithmetic."""
    bits = 8 * struct.calcsize(FORMATS[dtype])
    signed = dtype.startswith("Int")
    low = -(1 << (bits - 1)) if signed else 0
    high = (1 << (bits - signed)) - 1
    x = unpack(dtype, raw)
    result = []
    for offset in (0, 4):
        a, b, c, d = x[offset:offset + 4]
        if op == "sum_partial":
            # Two UInt64 planes per row in low, high order.
            for shift in (0, 64):
                result.extend((s >> shift) % (1 << 64) for s in (a+c, b+d))
            continue
        values = {
            "add": [2*v for v in (a, b, c, d)],
            "mul": [v*v for v in (a, b, c, d)],
            "matmul": [a*a+b*c, a*b+b*d, c*a+d*c, c*b+d*d],
            "reduce_sum": [a+b, c+d],
        }[op]
        result.extend(max(low, min(high, v)) for v in values)
    return result


def compare(left, right):
    counts = Counter()
    seen = set()
    boundaries = set()
    errors = {t: [0., 0.] for t in TOL}
    for line, (first, second) in enumerate(zip(left, right, strict=True), 1):
        a, b = (s.rstrip("\n").split("\t") for s in (first, second))
        op, expr, inputs, dtype, encoding, shape, raw = a
        where = f"case {line} {expr} {dtype} {shape}"
        if a[:3] != b[:3]:
            raise ValueError(f"{where} operator or input mismatch")
        if a[3:6] != b[3:6]:
            raise ValueError(f"{where} output descriptor mismatch {b[3:6]}")
        seen.add(op)
        counts["cases"] += 1
        rows, *args = inputs.split("|")
        size = int(rows) * math.prod(json.loads(shape))
        if encoding == "Q8_0":
            if raw != b[6] or len(bytes.fromhex(raw))*32 != size*34:
                raise ValueError(f"{where} Q8 block mismatch")
            counts["encoded"] += size
            continue
        if encoding != "Plain":
            raise ValueError(f"{where} unknown encoding {encoding}")
        xs, ys = unpack(dtype, raw), unpack(dtype, b[6])
        if len(xs) != size or len(ys) != size:
            raise ValueError(f"{where} wrong output length")
        if args:
            source, _, dims, _, data = args[0].split(":")
            if dims == "[2, 2]" and source not in TOL and op in {
                    "add", "mul", "matmul", "reduce_sum", "sum_partial"}:
                if dtype != ("UInt64" if op == "sum_partial" else source) or xs != integer_reference(op, source, data):
                    raise ValueError(f"{where} wrong wide arithmetic or saturation")
                boundaries.add((source, op))
        for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
            if dtype not in TOL:
                same = x == y
                counts["integer"] += 1
            elif math.isnan(x) or math.isnan(y):
                same = math.isnan(x) and math.isnan(y)
                counts["NaN"] += 1
            elif math.isinf(x) or math.isinf(y):
                same = x == y
                counts[str(x)] += 1
            else:
                delta = abs(x-y)
                scale = max(abs(x), abs(y))
                rel = delta/scale if scale else 0.
                errors[dtype] = [max(errors[dtype][0], delta), max(errors[dtype][1], rel)]
                counts[dtype] += 1
                counts["rounded"] += delta != 0
                same = delta <= TOL[dtype] * (1 + scale)
                if x == y == 0:
                    same = math.copysign(1., x) == math.copysign(1., y)
            if not same:
                raise ValueError(f"{where} element {i} differs {x} vs {y}")
    if seen != OPS or len(boundaries) != 40 or not all(counts[k] for k in ("NaN", "inf", "-inf")):
        raise ValueError(f"incomplete coverage {seen ^ OPS}, {len(boundaries)} boundary cases, {counts}")
    print(f"{len(seen)} operators, {len(boundaries)} boundary cases", dict(counts))
    for dtype, (absolute, relative) in errors.items():
        print(f"{dtype} max absolute {absolute:.9g}, max relative {relative:.9g}")


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as left, Path(sys.argv[2]).open() as right:
        compare(left, right)
