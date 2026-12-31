"""Report the first divergent MoE projections in the #149 trace on black."""
import csv
import ctypes
import math
from pathlib import Path

import numpy as np

root = Path("trace")
fma = ctypes.CDLL("libm.so.6").fmaf
fma.argtypes = [ctypes.c_float] * 3
fma.restype = ctypes.c_float


def read(mode, job, name, dtype="<f4"):
    return np.fromfile(root / mode / f"{job}.{name}", dtype)


def weights(kind):
    offset = 0
    for line in Path("model/model.txt").read_text().splitlines():
        if not line.startswith("tensor "):
            continue
        _, name, _, *dims = line.split()
        size = math.prod(map(int, dims))
        if name == f"blk.0.ffn_{kind}_exps.weight":
            codes = np.memmap("model/weights.bin", "i1", "r", offset, size)
            scales = np.memmap("model/weights.bin", "<f2", "r", offset + size, size // 32)
            return codes, scales
        plain = len(dims) == 1 or name.endswith(".ffn_gate_inp.weight")
        offset += 4 * size if plain else size // 32 * 34
    raise ValueError(kind)


def explain(kind, expert, col, x, cuda, metal):
    k = len(x) * 32 // 36
    codes, scales = weights(kind)
    offset = (expert * (1024 if kind == "down" else 512) + col) * k
    w = codes[offset:offset + k].astype(np.int32).reshape(-1, 32)
    y = w * x[:k].view("i1").reshape(-1, 32)
    dots = y.sum(axis=1)
    sa = x[k:].copy().view("<f2")[::2].astype("f")
    sb = scales[offset // 32:(offset + k) // 32].astype("f")
    c = m = 0.
    first = None
    blocks = []
    for b, (dot, a, scale) in enumerate(zip(dots, sa, sb)):
        c = fma(int(dot), a * scale, c)
        m = fma(np.float32(dot) * scale, a, m)
        blocks.append((b, int(dot), float(a), float(scale), c, m))
        if c != m and first is None:
            first = (b, int(dot), float(a), float(scale), c, m)
    assert c == float(cuda) and m == float(metal)
    if (kind, expert, col) == ("down", 22, 965):
        with open("blocks.csv", "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["block", "dot", "activation_scale", "weight_scale", "cuda", "metal"])
            writer.writerows(blocks)
    block, dot, a, w, left, right = first
    print(f"  {kind} expert={expert} column={col} CUDA={c} Metal={m}")
    print(f"  first different partial block={block} dot={dot} x={a} w={w} "
          f"CUDA={left} Metal={right}")


def inspect(job, skip):
    ids = read("cuda", job, "ids", "<u4")
    routes = np.flatnonzero(ids >= 16)
    ffn = read("cuda", job, "ffn", "u1").reshape(-1, 1152)
    for name in ["ffn", "ids", "shares"]:
        assert np.array_equal(read("cuda", job, name, "u1"), read("split", job, name, "u1"))
    wire = np.fromfile(root / f"{job}.wire", "u1")
    assert np.array_equal(wire, ffn[routes // 8].ravel())
    mac = np.fromfile(root / f"{job}.metal", "<f4").reshape(4, -1, 512)
    hidden = read("cuda", job, "packed", "u1").reshape(-1, 576)[routes]
    codes = hidden[:, :512].view("i1").astype("f").reshape(-1, 16, 32)
    scales = hidden[:, 512:].copy().view("<f2")[:, ::2, None]
    # Compare the actual Down operands. Q8_0 does not consume the Q8_1 sums.
    assert np.array_equal((codes * scales).reshape(-1, 512), mac[3])
    print(f"job={job} remote_routes={len(routes)} wire, IDs, shares and Down inputs match")
    for i, name in enumerate(["gate", "up", "down"]):
        a = read("cuda", job, name).reshape(len(ids), -1)[routes]
        b = mac[i] if i < 2 else read("split", job, name).reshape(len(ids), -1)[routes]
        diffs = np.argwhere((a != b) & (routes[:, None] >= skip * 8))
        r, col = diffs[0]
        expert = int(ids[routes[r]])
        print(f"  differences={len(diffs)} first route={routes[r]}")
        x = ffn[routes[r] // 8] if i < 2 else hidden[r]
        explain(name, expert, int(col), x, a[r, col], b[r, col])
    if job == 48:
        route = 384
        assert ids[route] == 22
        row = np.searchsorted(routes, route)
        for col in [933, 965]:
            explain("down", 22, col, hidden[row], a[row, col], b[row, col])


def trajectory():
    with open("cases.csv") as f:
        cases = [tuple(map(int, r)) for r in list(csv.reader(f))[1:]]
    assert [r[1] for r in cases[:169]] == list(range(169))
    changes = [(r[1], r[-1]) for i, r in enumerate(cases[:169])
               if i == 0 or cases[i - 1][-1] != r[-1]]
    print("prefix transitions", changes)
    assert changes[0] == (0, 42665) and changes[1] == (49, 438)
    rows = [r for r in cases if r[0] == 48 and r[3] - r[2] == 8192]
    assert len(rows) == 64 and [r[2] // 8192 for r in rows if r[-1] == 438] == [48]
    singles = [r[2] for r in cases if r[3] - r[2] == 1 and r[-1] == 438]
    print("single-element flips", singles)
    assert 394181 in singles
    for job in range(48):
        for name in ["down", "residual"]:
            assert np.array_equal(read("baseline", job, name), read("one", job, name))
    first_set = False
    for job in range(48, 72):
        def pair(name, dtype="f"):
            return [read(m, job, name, dtype).reshape(65, -1) for m in ("baseline", "one")]
        if job == 48:
            for name, col in [("down", 965), ("residual", 965)]:
                x, y = pair(name)
                assert np.argwhere(x != y).tolist() == [[48, col]]
                print(name, float(x[48, col]), float(y[48, col]))
        if job < 53:
            x, y = pair("attn", "u1")
            assert np.array_equal(x, y)
        x, y = pair("shares")
        if job == 49:
            print("layer 1 share differences", np.count_nonzero(x != y))
        x, y = pair("ffn", "u1")
        if job < 52:
            assert np.array_equal(x, y)
        if job == 52:
            assert np.array_equal(x[:, :1024], y[:, :1024])
            for v in [x, y]:
                print("layer 4 Q8_1 scale block 19", float(v[48, 1100:1102].view("<f2")[0]))
        x, y = pair("ids", "<u4")
        changed = np.flatnonzero((np.sort(x) != np.sort(y)).any(axis=1))
        if len(changed) and not first_set:
            row = changed[0]
            print("first changed expert set", job - 48, row, x[row], y[row])
            first_set = True
    assert first_set
    for m, token in [("baseline", 42665), ("one", 438), ("split", 438)]:
        scores = read(m, 167, "logits").reshape(2, -1)[1]
        assert np.argmax(scores) == token
        print(m, "raw scores [42665,438]", scores[[42665, 438]],
              "margin", float(scores[42665] - scores[438]))


if __name__ == "__main__":
    inspect(0, 0)
    inspect(48, 1)
    trajectory()
