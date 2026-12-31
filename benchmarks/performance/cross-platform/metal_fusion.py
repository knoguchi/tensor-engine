"""Compare Metal traces and saved checkpoints. Run from the repository root."""

import csv
import re
import sys
from pathlib import Path
from statistics import median

import numpy as np

here = Path(__file__).parent
old, new, trace = map(Path, sys.argv[1:])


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


def counts(samples):
    # The wind harness runs one warm-up plus ten measured loops. The weather
    # harness releases four models after every trajectory.
    assert (
        len(samples) == 5
        and samples[0][0] == 2816
        and all(n == 1200 for n, _ in samples[1:])
    )
    assert samples[0][1] % 11 == 0
    return {"wind": samples[0][1] // 11, "weather": sum(v for _, v in samples[1:])}


with (here / "metal-179-dispatches.csv").open() as f:
    baseline = counts(
        [(int(r["calls"]), int(r["dispatches"])) for r in csv.DictReader(f)]
    )
events = [
    (int(n), int(v))
    for n, v in re.findall(
        r"metal,model=\d+,calls=(\d+),dispatches=(\d+)", trace.read_text()
    )
]
assert len(events) == 13
dispatches = counts(events[:5])
for i in (5, 9):
    assert counts([events[0], *events[i : i + 4]]) == dispatches


def diff(a, b):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.abs(a - b).max())


def errors():
    a, b = [
        np.memmap(path / "mac-metal.bin", dtype="<f4", mode="r").reshape(32, 9, 96, 256)
        for path in (old, new)
    ]
    wind = diff(a, b)
    with np.load(old / "mac-metal.npz") as x, np.load(new / "mac-metal.npz") as y:
        assert len(x.files) == 20 and set(x.files) == set(y.files)
        weather = max(diff(x[k], y[k]) for k in x.files)
    return {"wind": wind, "weather": weather}


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "case",
        "before_ms",
        "after_ms",
        "time_saved_pct",
        "before_dispatches",
        "after_dispatches",
        "dispatches_saved_pct",
        "before_host_bytes",
        "after_host_bytes",
        "before_device_bytes",
        "after_device_bytes",
        "max_abs",
    ]
)
for case, err in errors().items():
    a, h, d = timings(here / "simulation-times.csv", case)
    b, j, e = timings(new / "mac-metal.csv", case)
    writer.writerow(
        [
            case,
            f"{a:.4f}",
            f"{b:.4f}",
            f"{100 * (1 - b / a):.2f}",
            baseline[case],
            dispatches[case],
            f"{100 * (1 - dispatches[case] / baseline[case]):.2f}",
            h,
            j,
            d,
            e,
            err,
        ]
    )
