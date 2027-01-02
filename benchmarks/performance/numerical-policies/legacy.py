"""Compare the current black trajectories and Granite outputs with the #263 archive."""
import csv
import sys
from pathlib import Path
from statistics import median

import numpy as np


def timings(path, case):
    with path.open() as f:
        return median(float(row["ms"]) for row in csv.DictReader(f) if row["case"] == case)


old = Path(sys.argv[1])
current = Path(sys.argv[2])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    ["workload", "device", "checks", "changed", "max_absolute_delta", "archived_ms", "current_ms"]
)
for device in ("cpu", "cuda"):
    label = f"black-{device}"
    a, b = old / "target/long" / label, current / "target/long" / label
    for suffix, case in ((".bin", "wind"), (".npz", "weather")):
        left, right = a.with_suffix(suffix), b.with_suffix(suffix)
        if case == "wind":
            pairs = [(np.fromfile(left, dtype=np.float32), np.fromfile(right, dtype=np.float32))]
        else:
            with np.load(left) as x, np.load(right) as y:
                assert sorted(x.files) == sorted(y.files)
                pairs = [(x[key], y[key]) for key in sorted(x.files)]
        assert all(x.shape == y.shape and x.dtype == y.dtype for x, y in pairs)
        assert all(np.isfinite(x).all() and np.isfinite(y).all() for x, y in pairs)
        changed = sum(np.count_nonzero(x != y) for x, y in pairs)
        delta = max(np.max(np.abs(x.astype(np.float64) - y)) for x, y in pairs)
        out.writerow([
            case, device, sum(x.size for x, _ in pairs), changed, f"{delta:.9g}",
            f"{timings(a.with_suffix('.csv'), case):.6f}",
            f"{timings(b.with_suffix('.csv'), case):.6f}",
        ])


def prediction(path):
    rows = list(csv.reader(path.read_text().splitlines()))
    tokens = [tuple(map(int, row[3].split())) for row in rows]
    assert tokens and len(set(tokens)) == 1 and len(tokens[0]) == 129, path
    return tokens[0]


results = {}
for device in ("cpu", "direct", "cuda"):
    previous = prediction(old / "target/stress" / f"black-{device}-granite-128.out")
    actual = prediction(current / f"granite-{device}.out")
    results[device] = actual
    out.writerow([
        "granite-128", device, len(previous),
        sum(x != y for x, y in zip(previous, actual)), "", "", "",
    ])
for device in ("direct", "cuda"):
    diff = [i for i, (a, b) in enumerate(zip(results["cpu"], results[device])) if a != b]
    print(f"{device} vs CPU token positions: {diff}", file=sys.stderr)
