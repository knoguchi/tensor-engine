"""Trace fresh input uploads and compare complete grouped pipeline cycles."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

from grouped import ROWS
from grouped_budget import BUDGETS, SHARED, extract
from grouped_cache import load
from grouped_chain import DEPTHS
from grouped_eviction import HISTORY, SKEW
from grouped_pipeline import MIB
from grouped_shared_io import MINIMUM

FULL = MINIMUM + 4096 * (512 + 8) * 4
LIMITS = sorted((MINIMUM, 184 * MIB, FULL, *BUDGETS))


def order(visits):
    return [(r, n, i) for n in DEPTHS for i in range(6) for r in visits]


def profile(path, folder, cases):
    extract(path, folder / "budget.csv", sequence=cases, reuse=True)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        copies = db.execute("""
            SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=1 ORDER BY correlationId
        """).fetchall()[2:]  # omit the two weights
        intervals = db.execute("""
            SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start
        """).fetchall()
    if len(copies) != 2 * len(cases):
        raise ValueError("unexpected upload count")
    # Union kernel intervals before intersecting with DMA to avoid double counting.
    kernels = []
    for a, b in intervals:
        if kernels and a <= kernels[-1][1]:
            kernels[-1] = (kernels[-1][0], max(b, kernels[-1][1]))
        else:
            kernels.append((a, b))
    with (folder / "copies.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "stages", "iteration", "bytes", "copy_ns", "kernel_overlap_ns"))
        for idx, (rows, depth, iteration) in enumerate(cases):
            pair = copies[2*idx:2*idx+2]
            if [c[2] for c in pair] != [rows * 512 * 4, rows * 8 * 4]:
                raise ValueError("missing fresh input or ID upload")
            overlap = sum(max(0, min(end, b) - max(start, a))
                          for start, end, _ in pair for a, b in kernels)
            writer.writerow((rows, depth, iteration, rows * 520 * 4,
                             sum(b-a for a, b, _ in pair), overlap))


def summarize(folder, limit, visits):
    cases = order(visits)
    trace = load(folder / "budget.csv", sequence=cases)
    copies = load(folder / "copies.csv", sequence=cases)
    with (folder / "times.csv").open() as f:
        samples = [tuple(map(int, row)) for row in list(csv.reader(f))[1:]]
    if [r[:2] for r in samples] != [(d, i) for d in DEPTHS for i in range(6)]:
        raise ValueError("unexpected pipeline cycles")
    storage = {r[3:] for r in samples}
    if len(storage) != 1:
        raise ValueError("unstable storage")
    held, pinned = storage.pop()
    for _, _, i, graphs, live, peak, _ in trace:
        if (graphs and i) or live != held + SHARED or peak > limit + SHARED:
            raise ValueError("unexpected recapture or storage")
    warm = [r for r in copies if r[2]]
    if any(size != rows*520*4 or not 0 <= both <= duration
           for rows, _, _, size, duration, both in warm):
        raise ValueError("inconsistent copy trace")
    fraction = sum(r[5] for r in warm) / sum(r[4] for r in warm)
    times = [median(r[2] for r in samples if r[0] == n and r[1]) / 1e6 for n in DEPTHS]
    return times, fraction, held / MIB, peak / MIB, trace[-1][-1] / MIB, pinned / MIB


def compare(root, traces=None):
    for mode, visits in (("uniform", ROWS), ("skew", SKEW)):
        for limit in LIMITS:
            path = Path(mode) / str(limit)
            if traces:
                profile(traces / path / "cache.sqlite", root / path, order(visits))
            old = None
            if limit in (MINIMUM, *BUDGETS):
                sequence = [(r, d, i) for d in DEPTHS for i in range(6)
                            for r in (visits if i else ROWS)]
                saved = load(HISTORY / "grouped-pr74" / path / "refresh.csv", sequence=sequence)
                old = [median(sum(r[3]+r[4] for r in saved if r[1:3] == (d, i))
                              for i in range(1, 6)) / 1e6 for d in DEPTHS]
            yield mode, limit, old, summarize(root / path, limit, visits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=HISTORY / "grouped-pr75")
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    print("| Order | Budget B | 2 ms | 4 ms | 8 ms | H2D overlap | Cache MiB | Live MiB | Pool MiB | Pinned MiB |")
    print("| --- |" + " ---: |" * 9)
    for mode, limit, old, (times, frac, held, live, pool, pinned) in compare(args.directory, args.traces):
        pairs = " | ".join((f"{old[i]:.3f}" if old else "—") + f" / {v:.3f}" for i, v in enumerate(times))
        print(f"| {mode} | {limit} | {pairs} | {frac:.1%} | {held:.2f} | {live:.2f} | {pool:g} | {pinned:.3f} |")
