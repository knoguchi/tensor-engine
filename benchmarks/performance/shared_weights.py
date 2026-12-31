"""Report medians for complete paired 16-call traces."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def report(path):
    groups = defaultdict(lambda: defaultdict(dict))
    with path.open() as source:
        for row in csv.DictReader(source):
            key = int(row["models"]), int(row["budget"])
            runs = groups[key][row["mode"]]
            assert row["trial"] not in runs
            assert int(row["peak"]) <= key[1]
            runs[row["trial"]] = row
    for (models, budget), modes in sorted(groups.items()):
        base, shared = modes["isolated"], modes["shared"]
        assert base.keys() == shared.keys() and len(base) == 10
        times = [statistics.median(int(r["ns"]) for r in runs.values()) / 1e6
                 for runs in (base, shared)]
        metrics = []
        for field in ("h2d", "d2h", "peak"):
            values = []
            for runs in (base, shared):
                value, = {int(r[field]) for r in runs.values()}
                values.append(value / 2**20)
            metrics.append(f"{values[0]:g} → {values[1]:g}")
        print(f"| {models} | {budget / 2**20:g} | {times[0]:.3f} → {times[1]:.3f} "
              f"| {100 * (times[1] / times[0] - 1):+.2f}% | " + " | ".join(metrics) + " |")


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else
           Path(__file__).parent / "history/shared-weights/black.csv")
