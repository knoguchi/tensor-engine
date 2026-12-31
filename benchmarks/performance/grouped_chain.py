"""Compare grouped GEMM chains and validate each copy in the separate CUDA trace."""

import argparse
import csv
from pathlib import Path
from statistics import median

from grouped import ROWS
from grouped_pipeline import MIB, extract

DEPTHS = (2, 4, 8)


def measurements(directory, reduced=False):
    with (directory / "chain.csv").open() as f:
        timings = iter(list(csv.DictReader(f)))
    with (directory / "copies.csv").open() as f:
        copies = iter([(int(r["copy_kind"]), int(r["bytes"])) for r in csv.DictReader(f)])

    def take(kind, size):
        actual = next(copies, None)
        if actual != (kind, size):
            raise ValueError(f"expected CUDA copy {(kind, size)}, got {actual}")
        return actual[1]

    # CUPTI kinds 1 and 2 are H2D and D2H. Two packed banks, then X and IDs per shape.
    for _ in range(2):
        take(1, 32 * 512 * 1024 // 32 * 34)
    results = []
    for rows in ROWS:
        take(1, rows * 512 * 4)
        take(1, rows * 8 * 4)
        for depth in DEPTHS:
            times = {"sum": []} if reduced else {"host": [], "device": []}
            transfers = {}
            for iteration in range(6):
                modes = reversed(times) if iteration % 2 else times
                for mode in modes:
                    h2d = d2h = 0
                    for stage in range(depth):
                        final = stage == depth - 1
                        if mode != "host" and not final:
                            continue
                        selections = 1 if reduced else 8
                        size = rows * selections * (512 if stage % 2 else 1024) * 4
                        d2h += take(2, size) + take(2, 4)  # F32 rows and index status
                        if not final:
                            h2d += take(1, size)
                    transfers[mode] = (h2d, d2h)
                    if iteration:
                        sample = next(timings, {})
                        key = tuple(sample.get(k) for k in ("rows", "stages", "iteration", "mode"))
                        if key != (str(rows), str(depth), str(iteration), mode):
                            raise ValueError(f"unexpected sample {key}")
                        ns = int(sample["elapsed_ns"])
                        if ns <= 0:
                            raise ValueError("invalid duration")
                        times[mode].append(ns)
            results.append((rows, depth, {
                m: (median(samples) / 1e6, *transfers[m]) for m, samples in times.items()
            }))
    if next(copies, None) or next(timings, None):
        raise ValueError("unexpected extra samples")
    return results


def summary(directory):
    results = []
    for rows, depth, modes in measurements(directory):
        host, h, d = modes["host"]
        device, h2, d2 = modes["device"]
        results.append((rows, depth, host, device, h, d, h2, d2))
    return results


def compare_sum(directory, baseline):
    previous = {(r, n): m["device"] for r, n, m in measurements(baseline)}
    for rows, depth, modes in measurements(directory, reduced=True):
        before, h, d = previous[rows, depth]
        after, h2, d2 = modes["sum"]
        yield rows, depth, before, after, h, d, h2, d2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--baseline", type=Path, help="compare --sum with the saved full device output")
    args = parser.parse_args()
    if args.trace:
        extract(args.trace, args.directory / "copies.csv")
    if args.baseline:
        print("| Rows | Stages | #61 ms | #62 ms | Speedup | #61 D2H MiB | #62 D2H MiB |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r, n, before, after, _, d, _, d2 in compare_sum(args.directory, args.baseline):
            print(f"| {r} | {n} | {before:.3f} | {after:.3f} | {before/after:.2f}× "
                  f"| {d/MIB:.2f} | {d2/MIB:.2f} |")
        raise SystemExit
    print("| Rows | Stages | Host ms | Device ms | Speedup | Host H2D / D2H MiB | Device H2D / D2H MiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rows, depth, host, device, h, d, h2, d2 in summary(args.directory):
        print(f"| {rows} | {depth} | {host:.3f} | {device:.3f} | {host/device:.2f}× "
              f"| {h/MIB:.0f} / {d/MIB:.0f} | {h2/MIB:.0f} / {d2/MIB:.0f} |")
