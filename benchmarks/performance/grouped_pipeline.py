"""Check CUDA copies and report unprofiled grouped_pipeline timings."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

from grouped import ROWS

MIB = 1 << 20


def extract(path, output):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        copies = db.execute(
            "SELECT copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"
        ).fetchall()
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("copy_kind", "bytes"))
        writer.writerows(copies)


def measurements(directory, resident=False):
    with (directory / "pipeline.csv").open() as f:
        timings = iter(list(csv.DictReader(f)))
    with (directory / "copies.csv").open() as f:
        copies = iter([(int(kind), int(size)) for kind, size in list(csv.reader(f))[1:]])

    def take(kind, size):
        actual = next(copies, None)
        if actual != (kind, size):
            raise ValueError(f"expected CUDA copy {(kind, size)}, got {actual}")
        return actual[1]

    # CUPTI kinds 1 and 2 are H2D and D2H. Exclude the one-time bank upload.
    take(1, 32 * 512 * 1024 // 32 * 34)
    results = []
    for rows in ROWS:
        times = {"inputs": []} if resident else {"host": [], "device": []}
        transfers = {}
        if resident:
            # Preload X and IDs once, then verify against one untimed #59 call.
            for _ in range(2):
                take(1, rows * 512 * 4)
                take(1, rows * 8 * 4)
            take(2, rows * 1024 * 4)
        for iteration in range(6):
            modes = list(times)
            if iteration % 2:
                modes.reverse()
            for mode in modes:
                h2d = 0 if resident else take(1, rows * 512 * 4) + take(1, rows * 8 * 4)
                d2h = 0
                if mode == "host":
                    size = rows * 8 * 1024 * 4
                    d2h += take(2, size)
                    h2d += take(1, size)
                d2h += take(2, rows * 1024 * 4)
                if resident:
                    d2h += take(2, 4)  # deferred index status
                transfers[mode] = (h2d, d2h)
                if iteration:
                    sample = next(timings, {})
                    expected = (str(rows), str(iteration), mode)
                    if tuple(sample.get(k) for k in ("rows", "iteration", "mode")) != expected:
                        raise ValueError(f"expected timing for {expected}")
                    ns = int(sample["elapsed_ns"])
                    if ns <= 0:
                        raise ValueError("invalid duration")
                    times[mode].append(ns)
        results.append((rows, {m: (median(t) / 1e6, *transfers[m]) for m, t in times.items()}))
    if next(copies, None) or next(timings, None):
        raise ValueError("unexpected extra samples")
    return results


def summary(directory):
    results = []
    for rows, modes in measurements(directory):
        host, h, d = modes["host"]
        device, h2, d2 = modes["device"]
        results.append((rows, host, device, h, d, h2, d2))
    return results


def compare_inputs(directory, baseline):
    previous = dict(measurements(baseline))
    for rows, modes in measurements(directory, resident=True):
        before, h, d = previous[rows]["device"]
        after, h2, d2 = modes["inputs"]
        yield rows, before, after, h, d, h2, d2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--baseline", type=Path, help="compare resident inputs with a saved host-input pipeline")
    args = parser.parse_args()
    if args.trace:
        extract(args.trace, args.directory / "copies.csv")
    if args.baseline:
        print("| Rows | #59 ms | #60 ms | Time saved | #59 H2D bytes | #60 H2D bytes | #59 D2H bytes | #60 D2H bytes |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r, before, after, h, d, h2, d2 in compare_inputs(args.directory, args.baseline):
            print(f"| {r} | {before:.4f} | {after:.4f} | {1-after/before:.2%} "
                  f"| {h:,} | {h2:,} | {d:,} | {d2:,} |")
        raise SystemExit
    print("| Rows | Host ms | Device ms | Speedup | Host H2D / D2H MiB | Device H2D / D2H MiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for rows, host, device, h, d, h2, d2 in summary(args.directory):
        print(f"| {rows} | {host:.4f} | {device:.4f} | {host/device:.2f}× "
              f"| {h/MIB:.3f} / {d/MIB:g} | {h2/MIB:.3f} / {d2/MIB:g} |")
