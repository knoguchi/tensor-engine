"""Compare black measurements. Use caller panels for the oversized baseline."""
import csv
from pathlib import Path
from statistics import median
import sys

folder = Path(__file__).parent
metrics = ["ns", "tiles", "h2d", "d2h", "peak_device", "peak_host_scratch"]


def read(name):
    groups = {}
    with (folder / f"{name}.csv").open() as source:
        for row in csv.DictReader(source):
            key = tuple(int(row[k]) for k in ("m", "n", "budget_mib"))
            assert row["matched"] == "true"
            assert int(row["peak_device"]) <= key[-1] << 20
            groups.setdefault(key, []).append(row)
    return {
        key: [median(int(r[k]) for r in rows) for k in metrics]
        for key, rows in groups.items()
    }


out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["layout", "m", "n", "budget_mib", "baseline", "change_pct"]
             + [f"{rev}_{k}" for rev in ("base", "axis") for k in metrics])
for suffix in ("", "-strided"):
    old, new = read("base" + suffix), read("axis" + suffix)
    panels = read("panels") if not suffix else {}
    assert old.keys() == new.keys() and panels.keys() <= old.keys()
    for key, after in new.items():
        before = panels.get(key, old[key])
        change = 100 * (after[0] / before[0] - 1)
        out.writerow(["matrix" if suffix else "vector", *key,
                      "manual-panels" if key in panels else "original",
                      round(change, 2), *before, *after])
