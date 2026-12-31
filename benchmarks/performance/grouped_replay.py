"""Measure steady-state grouped allocations, live pool bytes and pipeline time."""

import argparse
import csv
from pathlib import Path
import sqlite3

from grouped import ROWS
from grouped_chain import DEPTHS, measurements
from grouped_pipeline import MIB


def extract(path, output, *, setup_status=False):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        copies = db.execute("""
            SELECT correlationId, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=2 ORDER BY start
        """).fetchall()
        events = db.execute("""
            SELECT correlationId, memoryOperationType, bytes, localMemoryPoolUtilizedSize
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE localMemoryPoolAddress IS NOT NULL
            ORDER BY correlationId
        """).fetchall()
        allocs = db.execute("""
            SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cuMemAlloc%'
            ORDER BY r.correlationId
        """).fetchall()
    # Include setup and teardown in the accounting so a replay with no
    # allocation events still has the correct live byte count.
    live = 0
    usage = []
    for cid, op, size, used in events:
        if op == 0:
            live += size
        if op not in (0, 1) or live != used:
            raise ValueError("inconsistent pool utilization")
        if op == 1:
            live -= size
        usage.append((cid, live))
    if live or allocs != [(cid,) for cid, op, _, _ in events if op == 0]:
        raise ValueError("unbalanced pool or untracked allocation")
    calls = iter(copies)
    records = []
    for rows in ROWS:
        for depth in DEPTHS:
            if setup_status and next(calls)[1] != 4:
                raise ValueError("expected setup status")
            for iteration in range(6):
                end, size = next(calls)
                status, word = next(calls)
                if size != rows * 512 * 4 or word != 4:
                    raise ValueError("unexpected output or status copy")
                if iteration:
                    # The prior result can be freed just after the status copy.
                    # The first allocation or the retained storage determines peak.
                    initial = next(n for c, n in reversed(usage) if c < start)
                    peak = max([initial] + [n for c, n in usage if start < c < end])
                    count = sum(start < c < end for c, in allocs)
                    records.append((rows, depth, iteration, count, peak))
                start = status
    if next(calls, None):
        raise ValueError("unexpected extra copies")
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "stages", "iteration", "allocations", "peak_bytes"))
        writer.writerows(records)


def samples(directory, memory):
    with memory.open() as f:
        events = iter(list(csv.DictReader(f)))
    checks = iter((directory / "verify.log").read_text().splitlines())
    for r, n, modes in measurements(directory, reduced=True):
        ms, h, d = modes["sum"]
        check = next(checks)
        if h or d != r * 512 * 4 + 4 or not check.startswith(f"checked {r} rows, {n} stages,"):
            raise ValueError("unexpected transfers or shape")
        retained = int(check.split("workspace_bytes=")[1])
        counts, peaks = set(), []
        for i in range(1, 6):
            row = next(events)
            if tuple(int(row[k]) for k in ("rows", "stages", "iteration")) != (r, n, i):
                raise ValueError("unexpected replay sample")
            counts.add(int(row["allocations"]))
            peaks.append(int(row["peak_bytes"]))
        if len(counts) != 1 or min(peaks) < retained:
            raise ValueError("inconsistent replay")
        yield (r, n), (ms, counts.pop(), max(peaks) / MIB, retained / MIB)
    if next(events, None) or next(checks, None):
        raise ValueError("unexpected extra samples")


def results(directory, baseline):
    old = dict(samples(baseline, directory / "memory65.csv"))
    for key, current in samples(directory, directory / "memory66.csv"):
        yield key, old[key], current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--traces", type=Path, nargs=2, metavar=("PR65", "PR66"))
    args = parser.parse_args()
    if args.traces:
        for n, trace in enumerate(args.traces, 65):
            extract(trace, args.directory / f"memory{n}.csv")
    print("| Rows | Stages | #65 ms | #66 ms | Change | Allocations | Peak MiB | Retained MiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (r, n), (a, x, p, u), (b, y, q, v) in results(
        args.directory, Path(__file__).parent / "history/grouped-pr65"
    ):
        print(f"| {r} | {n} | {a:.3f} | {b:.3f} | {b/a-1:+.2%} | {x} → {y} | "
              f"{p:.2f} → {q:.2f} | {u:.2f} → {v:.2f} |")
