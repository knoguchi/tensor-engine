"""Compare planned scratch reservation with the saved growing cache."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

from grouped import ROWS
from grouped_cache import cycles, extract, load, replay
from grouped_chain import DEPTHS
from grouped_pipeline import MIB
from grouped_shared import profile, setup


def initialization(path):
    # Count instantiations and the first stream synchronization after the
    # first input upload for each depth. This includes any prior pool trim.
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        starts = [r[0] for r in db.execute("""
            SELECT correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=1 AND bytes=? ORDER BY start
        """, (ROWS[0] * 512 * 4,))]
        for depth, start in zip(DEPTHS, starts, strict=True):
            events = db.execute("""
                SELECT s.value, r.end-r.start FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON s.id=r.nameId
                WHERE r.correlationId>=? AND s.value IN
                    ('cuGraphLaunch','cuGraphInstantiateWithFlags','cuStreamSynchronize')
                ORDER BY r.start
            """, (start,))
            launches = captures = 0
            sync = None
            for name, duration in events:
                if name == "cuGraphLaunch":
                    launches += 1
                    if launches == len(ROWS):
                        break
                elif name == "cuGraphInstantiateWithFlags":
                    captures += 1
                elif sync is None:
                    sync = duration
            if launches != len(ROWS) or sync is None:
                raise ValueError("missing initialization events")
            yield depth, captures, sync


def trace(directory, paths):
    extract(paths[1], directory / "trace.csv")
    with (directory / "pool.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("pr", "peak_bytes", "reserved_bytes", "launches", "cold", "warm"))
        for pr, path in enumerate(paths, 69):
            writer.writerow((pr, *profile(path)))
    with (directory / "init.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("pr", "stages", "captures", "first_sync_ns"))
        for pr, path in enumerate(paths, 69):
            for depth, captures, sync in initialization(path):
                writer.writerow((pr, depth, captures, sync))


def results(directory, baseline):
    before = replay(baseline, shared=True)
    after = replay(directory)
    with (directory / "reserve.csv").open() as f:
        planned = {int(r["stages"]): (int(r["reserve_ns"]), int(r["scratch_bytes"]))
                   for r in csv.DictReader(f)}
    for r, n, i, prepare, _, size in load(directory / "cache.csv"):
        if not i:
            cost, scratch = planned[n]
            if r == ROWS[0]:
                live = scratch
                if not 0 < cost <= prepare:
                    raise ValueError("reservation must be included in first preparation")
            live += r * (512 + 8 + 512) * 4
            if live != size:
                raise ValueError("scratch changed during warmup")
    for key, group in before.items():
        a, b = (median(x[0] for x in samples) / 1e6 for samples in (group, after[key]))
        yield *key, a, b


def prepare_ms(directory, depth):
    return sum(row[3] for row in load(directory / "cache.csv")
               if row[1:3] == (depth, 0)) / 1e6


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--traces", type=Path, nargs=2, metavar=("PR69", "PR70"))
    args = parser.parse_args()
    current = args.directory
    baseline = Path(__file__).parent / "history/grouped-pr69"
    if args.traces:
        trace(current, args.traces)
    with (current / "init.csv").open() as f:
        counts = {(int(r["pr"]), int(r["stages"])): int(r["captures"]) for r in csv.DictReader(f)}
    print("| Stages | Preparation ms | Change | Graphs | First cycle ms | Resident ms | Change | Refresh 5 ms |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (n, a, _, u), (_, b, _, v) in zip(cycles(baseline), cycles(current), strict=True):
        x, y = prepare_ms(baseline, n), prepare_ms(current, n)
        print(f"| {n} | {x:.3f} → {y:.3f} | {y/x-1:+.2%} | {counts[69,n]} → {counts[70,n]} | "
              f"{setup(baseline,n):.3f} → {setup(current,n):.3f} | {a:.3f} → {b:.3f} | "
              f"{b/a-1:+.2%} | {u:.3f} → {v:.3f} |")
    print("\n| Rows | Stages | #69 ms | #70 ms | Change |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for r, n, a, b in results(current, baseline):
        print(f"| {r} | {n} | {a:.3f} | {b:.3f} | {b/a-1:+.2%} |")
    with (current / "pool.csv").open() as f:
        for row in csv.DictReader(f):
            print(f"#{row['pr']} peak {int(row['peak_bytes']) / MIB:.2f} MiB, "
                  f"reserved {int(row['reserved_bytes']) / MIB:.2f} MiB")
