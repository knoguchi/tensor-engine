"""Replay the 64-row join diagnosis and compare #115 to #112 and #114."""
import csv
import gzip
import sys
from pathlib import Path
from statistics import median

from regions import extract, read
from short_graph import comparison, history, probe, summary, timings


def collect(folder):
    extract(folder)
    for name in ("before", "after"):
        probe(folder, name, launches=7, size=16384)
    with gzip.open(folder / "controls.csv.gz", "wt") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mode", "trial", "elapsed_ns"])
        for mode in range(4):
            values = timings(folder / f"mode{mode}.csv")
            for trial in range(24, 1024):
                w.writerow([mode, trial, values[trial]])


def report(folder):
    changes = comparison(folder, "short-graph", 115)
    affected = [b for (_, k, n, m, rows, _), (_, b) in changes.items()
                if any(4096 < rows * width * 4 <= 16384 for width in (k, n, m))]
    print("Newly eligible", len(affected), sum(x > 0 for x in affected),
          median(affected), file=sys.stderr)
    for name in ("before", "after"):
        rows = list(read(folder, name+"_profile"))
        assert len(rows) == 1000
        summary(name, rows, 45)
        if name == "before":
            # Only split by traced wall time. Untraced samples are independent.
            for slow in (False, True):
                group = [{k: v for k, v in r.items() if k != "elapsed_ns"}
                         for r in rows if (int(r["traced_ns"]) >= 52000) == slow]
                if group:
                    print(("fast", "slow")[slow], len(group),
                          {k: median(int(r[k]) for r in group)
                           for k in group[0] if k.endswith("_ns")}, file=sys.stderr)
    controls = list(read(folder, "controls"))
    for mode in "0123":
        rows = [r for r in controls if r["mode"] == mode]
        assert len(rows) == 1000
        summary(mode, rows, 45)


if __name__ == "__main__":
    directory = history / "medium-graph"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        collect(directory)
    report(directory)
