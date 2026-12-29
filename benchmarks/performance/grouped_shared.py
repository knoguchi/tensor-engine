"""Compare shared and per-shape CUDA scratch across alternating row counts."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

from grouped import ROWS
from grouped_cache import cycles, extract, load, replay
from grouped_chain import DEPTHS
from grouped_pipeline import MIB


def profile(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        peak, reserved = db.execute("""
            SELECT max(localMemoryPoolUtilizedSize), max(localMemoryPoolSize)
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE localMemoryPoolAddress IS NOT NULL
        """).fetchone()
        events = db.execute("""
            SELECT s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId
            WHERE s.value IN ('cuGraphLaunch','cuGraphInstantiateWithFlags')
            ORDER BY r.start
        """).fetchall()
    launches = cold = warm = 0
    for name, in events:
        if name == "cuGraphLaunch":
            launches += 1
        elif launches % (6 * len(ROWS)) < len(ROWS):
            cold += 1
        else:
            warm += 1
    if launches != len(DEPTHS) * 6 * len(ROWS) or warm:
        raise ValueError("unexpected launch count or graph creation on a hit")
    return peak, reserved, launches, cold, warm


def compare(directory, baseline):
    old = replay(baseline)
    new = replay(directory, shared=True)
    for key in old:
        a, b = old[key], new[key]
        yield (*key, median(v[0] for v in a) / 1e6, median(v[0] for v in b) / 1e6,
               max(v[3] for v in a) / MIB, max(v[3] for v in b) / MIB)


def setup(directory, depth):
    return sum(r[3] + r[4] for r in load(directory / "cache.csv")
               if r[1] == depth and r[2] == 0) / 1e6


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--traces", type=Path, nargs=2, metavar=("PR68", "PR69"))
    args = parser.parse_args()
    current = args.directory
    baseline = Path(__file__).parent / "history/grouped-pr68"
    if args.traces:
        extract(args.traces[1], current / "trace.csv", shared=True)
        with (current / "pool.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("pr", "peak_bytes", "reserved_bytes", "launches", "cold", "warm"))
            for i, path in enumerate(args.traces, 68):
                writer.writerow((i, *profile(path)))
    print("| Rows | Stages | #68 ms | #69 ms | Change | Live MiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for r, n, a, b, p, q in compare(current, baseline):
        print(f"| {r} | {n} | {a:.3f} | {b:.3f} | {b/a-1:+.2%} | {p:.2f} → {q:.2f} |")
    print("\n| Stages | Cold ms | Resident ms | Change | Refresh 5 ms | Change | Refresh 1 ms |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (n, a, x, u), (_, b, y, v) in zip(cycles(baseline), cycles(current), strict=True):
        print(f"| {n} | {setup(baseline,n):.3f} → {setup(current,n):.3f} | "
              f"{a:.3f} → {b:.3f} | {b/a-1:+.2%} | {u:.3f} → {v:.3f} | {v/u-1:+.2%} | "
              f"{x:.3f} → {y:.3f} |")
