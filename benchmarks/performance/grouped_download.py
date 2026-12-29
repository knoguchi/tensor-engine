"""Measure overlap of grouped output copies with kernels and input copies."""

import argparse
import csv
from pathlib import Path
import sqlite3

from grouped import ROWS
from grouped_cache import load
from grouped_eviction import HISTORY, SKEW
from grouped_overlap import LIMITS, order, profile, summarize
from grouped_shared_io import MINIMUM

UPLOAD_ONLY = MINIMUM + 128 * 520 * 4
PAIRED = MINIMUM + 4096 * (520 + 512) * 4
BUDGETS = sorted((*LIMITS, UPLOAD_ONLY, PAIRED))


def union(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], b)
        else:
            result.append((a, b))
    return result


def intersect(left, right):
    """Intersect two ordered lists of disjoint intervals."""
    j = 0
    for a, b in left:
        while j < len(right) and right[j][1] <= a:
            j += 1
        k = j
        while k < len(right) and right[k][0] < b:
            yield max(a, right[k][0]), min(b, right[k][1])
            k += 1


def downloads(path, output, cases):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        copies = db.execute("""
            SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=2 AND bytes>4 ORDER BY correlationId
        """).fetchall()
        kernels = union(db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL"))
        uploads = union(db.execute("""
            SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1
        """))
    both = list(intersect(kernels, uploads))
    records = []
    for (start, end, size), (rows, depth, i) in zip(copies, cases, strict=True):
        if size != rows * 512 * 4:
            raise ValueError("unexpected download size")
        overlap = [sum(b-a for a, b in intersect([(start, end)], intervals))
                   for intervals in (kernels, both)]
        records.append((rows, depth, i, size, end-start, *overlap))
    with output.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "stages", "iteration", "bytes", "download_ns",
                         "kernel_overlap_ns", "three_way_ns"))
        writer.writerows(records)


def fractions(path, visits):
    samples = load(path, sequence=order(visits))
    if any(size != r*512*4 or not 0 <= three <= kernel <= duration
           for r, _, _, size, duration, kernel, three in samples):
        raise ValueError("invalid output overlap")
    duration, kernel, three = (sum(r[j] for r in samples if r[2]) for j in (4, 5, 6))
    return kernel / duration, three / duration


def compare(root, traces=None, baseline_traces=None):
    for mode, visits in (("uniform", ROWS), ("skew", SKEW)):
        for limit in BUDGETS:
            path = Path(mode) / str(limit)
            folder = root / path
            if traces:
                source = traces / path / "cache.sqlite"
                profile(source, folder, order(visits))
                downloads(source, folder / "downloads.csv", order(visits))
            if limit in LIMITS:
                old = HISTORY / "grouped-pr75" / path
                baseline = HISTORY / "grouped-pr76" / path / "downloads75.csv"
                if baseline_traces:
                    baseline = folder / "downloads75.csv"
                    downloads(baseline_traces / path / "cache.sqlite", baseline, order(visits))
                yield mode, limit, 75, summarize(old, limit, visits), fractions(baseline, visits)
            yield mode, limit, 76, summarize(folder, limit, visits), fractions(folder / "downloads.csv", visits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HISTORY / "grouped-pr76")
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--baseline-traces", type=Path)
    args = parser.parse_args()
    print("| Order | Budget B | PR | 2 ms | 4 ms | 8 ms | H2D | D2H | All three | Cache MiB | Live MiB | Pool MiB | Pinned MiB |")
    print("| --- | ---: | --- |" + " ---: |" * 10)
    for mode, limit, pr, data, (down, triple) in compare(args.directory, args.traces, args.baseline_traces):
        times, up, held, live, pool, pinned = data
        stages = " | ".join(f"{t:.3f}" for t in times)
        print(f"| {mode} | {limit} | #{pr} | {stages} | {up:.1%} | {down:.1%} | {triple:.1%} | "
              f"{held:.2f} | {live:.2f} | {pool:g} | {pinned:.3f} |")
