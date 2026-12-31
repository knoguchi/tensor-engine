"""Write one set of inputs to copy to both machines. Run from the repo root."""

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["examples/lbm", "examples/weather"]
from dynamics import BASE, STATE, initial, stage
from kessler import physics
from lbm import graph, setup

root = Path("target/fixtures")
root.mkdir(parents=True, exist_ok=True)


def save(name, source, inputs):
    (root / f"{name}.te").write_text(source)
    with (
        (root / f"{name}.txt").open("w") as meta,
        (root / f"{name}.bin").open("wb") as data,
    ):
        for a, shared in inputs:
            assert a.dtype in (np.dtype("<u4"), np.dtype("<f4"))
            print(a.dtype.str, int(shared), *a.shape, file=meta)
            a.tofile(data)


rng = np.random.default_rng(404)
for n in (64, 512):
    x, w, bias = [
        rng.uniform(-0.25, 0.25, shape).astype("<f4")
        for shape in [(n, n), (n, n), (n,)]
    ]
    save(
        f"dense{n}",
        """(graph (per_row x Float32) (shared w Float32)
    (shared b Float32) (output (max (add (matmul x w) b) 0.0)))""",
        [(x, False), (w, True), (bias, True)],
    )

y, x = np.indices((240, 448))
mask = (x - 108) ** 2 + (y - 120) ** 2 < 9**2
links, inlet, start = setup(mask, 0.075)
save(
    "d2q9",
    graph(mask.size, 1 / (0.5 + 3 * 0.075 * 18 / 100)),
    [(links.ravel(), True), (inlet, True), (start.ravel(), False)],
)

a = initial((16, 32, 32), 1000, 500)
a.update({old: a[k] for old, k in zip(BASE, STATE)})
for name, g in [("dynamics", stage(0.5 / 3, 1000, 500)), ("rain", physics(0.5, 500))]:
    if name == "rain":
        for k in ("cloud", "rain"):
            a[k] = rng.uniform(0, 0.003, a[k].shape).astype("<f4")
    save(name, g.source, [(a[k].ravel(), False) for k in g.fields + g.maps])
