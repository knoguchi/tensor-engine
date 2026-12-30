"""Replay CUDA kernel and DMA intervals for the tiled MatMul pipeline."""
import csv
import gzip
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from tile_cost import collect, history


def trace(folder, mode):
    raw = folder / (mode + ".sqlite")
    path = folder / (mode + ".csv.gz")
    if raw.exists():
        with sqlite3.connect(raw.as_uri() + "?mode=ro", uri=True) as db, gzip.open(path, "wt") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["start", "end", "kind", "bytes", "stream"])
            writer.writerows(db.execute("""
                SELECT start,end,copyKind,bytes,streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY
                UNION ALL SELECT start,end,0,0,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY 1
            """))
    with gzip.open(path, "rt") as f:
        rows = csv.reader(f)
        next(rows)
        for row in rows:
            yield tuple(map(int, row))


def intervals(events):
    # Sweep endpoints, counting simultaneous uploads/downloads once.
    points = sorted((t, kind, delta) for a, b, kind, _, _ in events
                    for t, delta in ((a, 1), (b, -1)))
    active = [0, 0, 0]
    last = points[0][0]
    compute = transfer = both = triple = 0
    for t, kind, delta in points:
        dt = t - last
        if all(active):
            triple += dt
        if active[0]:
            compute += dt
        if active[1] or active[2]:
            transfer += dt
            if active[0]:
                both += dt
        active[kind] += delta
        last = t
    assert compute and transfer and not any(active)
    return 100*both/transfer, 100*compute/(last-points[0][0]), 100*both/compute, triple/1000


def activity(folder, mode, measurements):
    events = trace(folder, mode)
    result = {}
    # The example emits four complete calls per shape, including warmups.
    for key, (_, (_, up, down)) in measurements.items():
        runs = []
        for trial in range(4):
            batch = []
            sent = received = 0
            while received < down:
                item = next(events)
                batch.append(item)
                if item[2] == 1:
                    sent += item[3]
                if item[2] == 2:
                    received += item[3]
            assert (sent, received) == (up, down), (key, trial, sent, received, up, down)
            if trial >= 2:
                runs.append(intervals(batch))
        result[key] = tuple(map(median, zip(*runs)))
    assert next(events, None) is None
    return result


def report(folder):
    old = collect(history / "tile-cost")
    new = collect(folder)
    assert old.keys() == new.keys()
    sync = activity(folder, "sync", old)
    pipe = activity(folder, "pipe", new)
    print("| K×N | Rows | Budget MiB | Time ms | Saved | H2D / D2H MiB | Peak MiB | DMA overlap % | Kernel active % | All three µs |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    groups = defaultdict(list)
    for key in sorted(old):
        k, n, m, budget = key
        before, counters = old[key]
        after, (peak, up, down) = new[key]
        assert counters == (peak, up, down)
        a, b = sync[key], pipe[key]
        saved = 100*(1-after/before)
        print(f"| {k}×{n} | {m} | {budget/2**20:g} | {before:.3f} / {after:.3f} | "
              f"{saved:.2f}% | {up/2**20:.4f} / {down/2**20:g} | {peak/2**20:.4f} | "
              f"{a[0]:.2f} / {b[0]:.2f} | {a[1]:.2f} / {b[1]:.2f} | {b[3]:.2f} |")
        if budget < 4*(m*k+k*n+m*n):
            groups["all"].append((saved, *a, *b))
            groups["split" if budget < 4*k*n else "rows"].append((saved, *a, *b))
    for group, values in groups.items():
        print(group, [round(median(v), 2) for v in zip(*values)], file=sys.stderr)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else history / "tile-pipeline")
