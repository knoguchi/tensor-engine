"""Shared trajectory checks and timing summaries for the Mac simulations."""

import csv
from statistics import median

import numpy as np


def timings(path, case):
    with path.open() as data:
        rows = [
            r
            for r in csv.DictReader(data)
            if r["backend"] == "mac-metal" and r["case"] == case
        ]
    assert len(rows) == (10 if case == "wind" else 3)
    return (
        median(float(row["ms"]) for row in rows),
        max(int(row["host_bytes"]) for row in rows),
        max(int(row["device_bytes"]) for row in rows),
    )


def diff(a, b):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.abs(a - b).max())


def errors(old, new):
    a, b = [
        np.memmap(path / "mac-metal.bin", dtype="<f4", mode="r").reshape(32, 9, 96, 256)
        for path in (old, new)
    ]
    wind = diff(a, b)
    with np.load(old / "mac-metal.npz") as x, np.load(new / "mac-metal.npz") as y:
        assert len(x.files) == 20 and set(x.files) == set(y.files)
        weather = max(diff(x[k], y[k]) for k in x.files)
    return {"wind": wind, "weather": weather}
