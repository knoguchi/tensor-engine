"""Verify #120 / #121 warm runs and print a Markdown comparison."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "history/branch-pressure"
COUNTERS = "h2d d2h evictions spill reload peak matched".split()


def collect(name):
    timings = defaultdict(list)
    counters = {}
    for run in range(1, 7):
        samples = defaultdict(dict)
        path = ROOT / f"{name}{run}.csv"
        with (path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
            for row in csv.DictReader(f):
                key = tuple(int(row[k]) for k in ("k", "n", "rows", "budget"))
                trial = int(row["trial"])
                assert trial not in samples[key] and float(row["max_error"]) == 0
                samples[key][trial] = int(row["elapsed_ns"])
                values = tuple(int(row[k]) for k in COUNTERS)
                assert counters.setdefault(key, values) == values and values[5] <= key[-1]
        for key, times in samples.items():
            assert set(times) == set(range(4, 25))
            timings[key].append(median(times.values()))
    assert len(timings) == 32 and all(len(v) == 6 for v in timings.values())
    return {key: (median(v) / 1000, counters[key]) for key, v in timings.items()}


def compare():
    old, new = collect("baseline"), collect("current")
    print("| K×N | Rows | Budget B | Time µs | Saved | H2D B | D2H B | Evictions | Peak B |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    groups = defaultdict(list)
    for key in sorted(old):
        k, n, rows, budget = key
        one = 4 * (k * n + rows * (k + n))
        level = [one, one + 4 * rows, one + 4 * rows * n, 128 << 20].index(budget)
        before, a = old[key]
        after, b = new[key]
        assert all(y <= x for x, y in zip(a[:5], b[:5])) and b[6] >= a[6]
        saved = 100 * (1 - after / before)
        groups[level].append(saved)
        metrics = " | ".join(str(a[i]) if a[i] == b[i] else f"{a[i]} / {b[i]}" for i in (0, 1, 2, 5))
        print(f"| {k}×{n} | {rows} | {budget} | {before:.3f} / {after:.3f} | {saved:.2f}% | {metrics} |")
    for level, savings in groups.items():
        print(level, "median/min/max", *(round(f(savings), 2) for f in (median, min, max)), file=sys.stderr)


if __name__ == "__main__":
    compare()
