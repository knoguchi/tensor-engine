"""Compare pool usage and wall time for ordered and fused grouped chain sums."""

import argparse
import csv
import sqlite3
from pathlib import Path

from grouped import ROWS
from grouped_chain import DEPTHS, measurements
from grouped_pipeline import MIB, extract


def extract_peaks(path, output, ordered):
    # CUDA reports the utilized size after allocations and before frees.
    # Exclude driver allocations outside the stream-ordered pool.
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        events = iter(db.execute("""
            SELECT memoryOperationType, bytes, localMemoryPoolUtilizedSize
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE localMemoryPoolAddress IS NOT NULL
            ORDER BY start, rowid
        """).fetchall())
    live = 0

    def take():
        nonlocal live
        op, size, used = next(events)
        if op == 0:
            live += size
        if live != used or op not in (0, 1):
            raise ValueError("inconsistent CUDA pool accounting")
        if op == 1:
            live -= size
        return used

    # Status word, then two banks (raw upload, packed allocation, raw free).
    for _ in range(7):
        take()
    records = []
    for rows in ROWS:
        take()
        take()
        base = live
        if base != 4 + 34 * MIB + rows * (512 + 8) * 4:
            raise ValueError("unexpected input allocations")
        for depth in DEPTHS:
            for i in range(6):
                # Each stage allocates packed activations, routes and output.
                # The ordered path also allocates a separate reduction result.
                peak = max(take() for _ in range(2 * (3 * depth + int(ordered))))
                if live != base:
                    raise ValueError("unbalanced pipeline allocations")
                records.append((rows, depth, i, base, peak))
        take()
        take()
    for _ in range(3):
        take()
    if live or next(events, None):
        raise ValueError("unexpected pool events")
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "stages", "iteration", "base_bytes", "peak_bytes"))
        writer.writerows(records)


def results(directory, baseline):
    def load(path, peaks):
        with peaks.open() as f:
            samples = iter(list(csv.DictReader(f)))
        for rows, depth, modes in measurements(path, reduced=True):
            times, h, d = modes["sum"]
            if h or d != rows * 512 * 4 + 4:
                raise ValueError("unexpected host copies")
            sizes = []
            for i in range(6):
                row = next(samples)
                if tuple(int(row[k]) for k in ("rows", "stages", "iteration")) != (rows, depth, i):
                    raise ValueError("missing peak sample")
                if i:
                    sizes.append(int(row["peak_bytes"]))
            yield (rows, depth), (times, max(sizes) / MIB)
        if next(samples, None):
            raise ValueError("extra peak sample")

    old = dict(load(baseline, directory / "peak62.csv"))
    for key, current in load(directory, directory / "peak63.csv"):
        yield (*key, *old[key], *current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--traces", nargs=2, type=Path, metavar=("ORDERED", "FUSED"))
    args = parser.parse_args()
    if args.traces:
        previous, fused = args.traces
        extract_peaks(previous, args.directory / "peak62.csv", True)
        extract_peaks(fused, args.directory / "peak63.csv", False)
        extract(fused, args.directory / "copies.csv")
    print("| Rows | Stages | #62 ms | #63 ms | Time change | #62 peak MiB | #63 peak MiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rows, depth, old, a, new, b in results(args.directory, args.baseline):
        print(f"| {rows} | {depth} | {old:.3f} | {new:.3f} | {new/old-1:+.2%} | {a:.2f} | {b:.2f} |")
