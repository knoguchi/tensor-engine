"""Writes `cases.txt`: operators applied by NumPy to random operands.

Run this after changing the cases: python3 generate.py

Each case is one line for the operator, one for every operand, and one for the
result. An operand is constant (one tensor for all rows) or has a tensor per
row. NumPy computes every row separately, so batching is tested as well.
"""

from pathlib import Path

import numpy as np

ROWS = 3
rng = np.random.default_rng(1)
lines = []


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def top_k(x, k):
    return np.argsort(-x, axis=-1, kind="stable")[..., :k].astype(np.uint32)


def write(kind, tensor, is_constant=False):
    shape = ",".join(map(str, tensor.shape if is_constant else tensor.shape[1:]))
    values = " ".join(repr(v) for v in tensor.ravel().tolist())
    storage = "constant" if is_constant else "rows"
    lines.append(f"{kind};{tensor.dtype};{storage};{shape};{values}")


def case(op, function, *operands):
    """`operands` are functions that make the tensor of one row."""
    for dtype in (np.float32, np.float64):
        for constant in range(1 << len(operands)):
            values = []
            for i, make in enumerate(operands):
                is_constant = bool(constant >> i & 1)
                tensors = [make() for _ in range(1 if is_constant else ROWS)]
                tensors = [t if t.dtype == np.uint32 else t.astype(dtype) for t in tensors]
                values.append((tensors, is_constant))
            lines.append(f"case;{op}")
            for tensors, is_constant in values:
                write("operand", tensors[0] if is_constant else np.stack(tensors), is_constant)
            rows = [function(*(t[0 if c else row] for t, c in values)) for row in range(ROWS)]
            write("result", np.stack(rows))


def normal(*shape):
    return lambda: rng.normal(size=shape)


def positive(*shape):
    return lambda: rng.uniform(0.1, 9.0, size=shape)


def few_values(*shape):
    """Has equal elements, to test the order of ties."""
    return lambda: rng.integers(0, 3, size=shape).astype(np.float64)


def indices(limit, *shape):
    return lambda: rng.integers(0, limit, size=shape).astype(np.uint32)


for shape in ((), (4,), (2, 3)):
    case("exp", np.exp, normal(*shape))
    case("sqrt", np.sqrt, positive(*shape))
    case("reciprocal", lambda x: 1 / x, positive(*shape))

for lhs, rhs in (
    ((), ()), ((4,), (4,)), ((2, 3), ()), ((), (2, 3)), ((2, 3), (3,)), ((2, 1), (2, 3)),
    ((2, 1, 3), (4, 1)), ((1, 3), (2, 1)), ((2, 0), (1, 1)), ((1,), (2, 1)),
):  # fmt: skip
    case("add", np.add, normal(*lhs), normal(*rhs))
    case("mul", np.multiply, normal(*lhs), normal(*rhs))

for shape in ((4,), (2, 3, 4), (3, 0, 2)):
    for axis in range(len(shape)):
        case(f"reduce_sum {axis}", lambda x: x.sum(axis=axis, keepdims=True), normal(*shape))

case("softmax", softmax, normal(5))
case("softmax", softmax, lambda: rng.normal(size=(2, 3, 4)) * 1000)

for lhs, rhs, axis in (((2,), (3,), 0), ((2, 1, 2), (2, 3, 2), 1), ((2, 2), (2, 3), 1), ((0, 2), (1, 2), 0)):
    case(f"concat {axis}", lambda a, b: np.concatenate([a, b], axis=axis), normal(*lhs), normal(*rhs))

for shape, axis, start, length in (((5,), 0, 1, 3), ((3, 4, 2), 1, 2, 2), ((3, 4), 0, 0, 3), ((3, 4), 1, 4, 0)):
    case(
        f"slice {axis} {start} {length}",
        lambda x: x.take(range(start, start + length), axis=axis),
        normal(*shape),
    )

for shape, dims, target in (
    ((2, 6), "=0 2 _", (2, 2, 3)), ((2, 3), "_", (6,)), ((1,), "", ()), ((2, 3, 4), "_ =2", (6, 4)),
):  # fmt: skip
    case(f"reshape {dims}".strip(), lambda x: x.reshape(target), normal(*shape))

for shape, permutation in (((2, 3), (1, 0)), ((2, 3, 4), (1, 0, 2)), ((2, 3, 4), (2, 0, 1)), ((2, 1, 3, 2), (0, 3, 1, 2))):
    text = " ".join(map(str, permutation))
    case(f"transpose {text}", lambda x: x.transpose(permutation), normal(*shape))

for shape, axis, selected in (((5,), 0, (3,)), ((4, 3), 0, (2, 2)), ((2, 4, 3), 1, (5,)), ((3, 4), 1, ()), ((3, 4), 0, (0,))):
    case(
        f"gather {axis}",
        lambda x, i: np.take(x, i.astype(np.int64), axis=axis),
        normal(*shape),
        indices(shape[axis], *selected),
    )

for k in (1, 3, 6):
    for make in (normal(2, 6), few_values(2, 6)):
        case(f"top_k_values {k}", lambda x: np.take_along_axis(x, top_k(x, k).astype(np.int64), -1), make)
        case(f"top_k_indices {k}", lambda x: top_k(x, k), make)

for lhs, rhs in (
    ((3,), (3, 2)), ((2, 3), (3, 4)), ((5, 2, 3), (3, 4)), ((2, 3), (5, 3, 4)),
    ((4, 1, 2, 3), (5, 3, 2)), ((2, 2, 0), (0, 3)),
):  # fmt: skip
    case("matmul", np.matmul, normal(*lhs), normal(*rhs))

# A right operand made by `gather` is multiplied in place.
for lhs, matrices, selected in (((2, 1, 3), (4, 3, 5), (2,)), ((2, 1, 1, 3), (4, 3, 5), (2, 3)), ((2, 3), (4, 3, 5), ())):
    case(
        "gather_matmul",
        lambda a, b, i: a @ b[i.astype(np.int64)],
        normal(*lhs),
        normal(*matrices),
        indices(matrices[0], *selected),
    )

Path(__file__).with_name("cases.txt").write_text("\n".join(lines) + "\n")
