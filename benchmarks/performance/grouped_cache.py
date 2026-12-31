"""Check alternating CUDA graph shapes and compare replay with PR #67."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

from grouped import ROWS
from grouped_chain import DEPTHS
from grouped_pipeline import MIB
from grouped_replay import samples


def visits():
    for depth in DEPTHS:
        for iteration in range(6):
            for rows in ROWS:
                yield rows, depth, iteration


def extract(path, output, *, shared=False):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        launches = iter(db.execute("""
            SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value='cuGraphLaunch'
            ORDER BY r.start
        """).fetchall())
        kernels = db.execute("""
            SELECT correlationId, graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE graphNodeId IS NOT NULL ORDER BY start
        """).fetchall()
        copies = iter(db.execute("""
            SELECT correlationId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start
        """).fetchall())
        events = db.execute("""
            SELECT correlationId, memoryOperationType, bytes, localMemoryPoolUtilizedSize
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE localMemoryPoolAddress IS NOT NULL
            ORDER BY correlationId
        """).fetchall()
    live, usage = 0, []
    for cid, op, size, used in events:
        if op == 0:
            live += size
        if live != used or op not in (0, 1):
            raise ValueError("inconsistent pool accounting")
        if op:
            live -= size
        usage.append((cid, live))
    if live:
        raise ValueError("unbalanced allocations")

    def copy(kind, size):
        cid, actual, count = next(copies)
        if (actual, count) != (kind, size):
            raise ValueError("unexpected transfer")
        return cid

    for _ in range(2):
        copy(1, 17 * MIB)
    records, graphs = [], {}
    for rows, depth, iteration in visits():
        if not iteration:
            copy(1, rows * 512 * 4)
            copy(1, rows * 8 * 4)
            previous = copy(2, 4)
        launch, = next(launches)
        nodes = [n for c, n in kernels if c == launch]
        if len(nodes) != 2 * depth + 2 + int(rows < 1024):
            raise ValueError("unexpected graph size")
        # Growth can rebind earlier shapes while populating shared scratch.
        # Once the first cycle ends, every hit must reuse its graph.
        if (iteration or not shared) and graphs.setdefault((rows, depth), nodes) != nodes:
            raise ValueError("graph replaced")
        result = copy(2, rows * 512 * 4)
        status = copy(2, 4)
        if not previous < launch < result < status or any(previous < c < status for c, _ in usage):
            raise ValueError("unexpected allocation or copy order during replay")
        held = next(n for c, n in reversed(usage) if c < launch)
        records.append((rows, depth, iteration, launch, nodes[0], held))
        previous = status
    if next(launches, None) or next(copies, None):
        raise ValueError("extra CUDA work")
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "stages", "iteration", "launch", "first_node", "live_bytes"))
        writer.writerows(records)


def load(path, *, sequence=None):
    with path.open() as f:
        data = [tuple(map(int, row)) for row in list(csv.reader(f))[1:]]
    if [r[:3] for r in data] != list(visits() if sequence is None else sequence):
        raise ValueError("incorrect shape sequence")
    return data


def replay(directory, *, shared=False):
    cache, one, five, trace = [load(directory / name) for name in
                               ("cache.csv", "one.csv", "five.csv", "trace.csv")]
    groups, nodes = {}, {}
    for row, a, b, event in zip(cache, one, five, trace, strict=True):
        r, n, i, prepare, elapsed, size = row
        key = r, n
        check_node = i or not shared
        if event[-1] != size + 34 * MIB + 4 or (check_node and nodes.setdefault(key, event[-2]) != event[-2]):
            raise ValueError("wrong live bytes or graph identity")
        if size != b[-1] or a[-1] > size or (prepare == 0) != (i > 0):
            raise ValueError("invalid cache size or setup")
        if i:
            groups.setdefault(key, []).append((elapsed, a[3] + a[4], b[3] + b[4], event[-1]))
    return groups


def results(directory, baseline):
    old = dict(samples(baseline, baseline / "memory67.csv"))
    for key, group in replay(directory).items():
        ms, _, peak, _ = old[key]
        hits, single, many, live = zip(*group)
        yield (*key, ms, median(hits) / 1e6, peak, max(live) / MIB,
               median(single) / 1e6, median(many) / 1e6)


def cycles(directory):
    runs = [load(directory / file) for file in ("cache.csv", "one.csv", "five.csv")]
    for depth in DEPTHS:
        def cycle_ms(data):
            return median(sum(row[3] + row[4] for row in data if row[1:3] == (depth, i))
                          for i in range(1, 6)) / 1e6

        yield (depth, *(cycle_ms(data) for data in runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.trace:
        extract(args.trace, args.directory / "trace.csv")
    print("| Rows | Stages | #67 ms | Hit ms | Change | Peak MiB | Refresh 1 ms | Refresh 5 ms | Change |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r, n, a, b, p, q, u, v in results(args.directory, Path(__file__).parent / "history/grouped-pr67"):
        print(f"| {r} | {n} | {a:.3f} | {b:.3f} | {b/a-1:+.2%} | {p:.2f} → {q:.2f} | "
              f"{u:.3f} | {v:.3f} | {v/u-1:+.2%} |")
    print("\n| Stages | Resident ms | Refresh 1 ms | Refresh 5 ms | Refresh change |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for n, t, a, b in cycles(args.directory):
        print(f"| {n} | {t:.3f} | {a:.3f} | {b:.3f} | {b/a-1:+.2%} |")
