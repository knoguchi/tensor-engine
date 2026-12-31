"""Compare auto dispatch against ordered and fused grouped chain baselines."""

import argparse
import csv
from pathlib import Path
import sqlite3

from grouped import ROWS
from grouped_chain import DEPTHS, measurements
from grouped_pipeline import extract


def dispatch(trace, output):
    with sqlite3.connect(trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        names = iter(row[0] for row in db.execute("""
            SELECT s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName ORDER BY k.start
        """).fetchall())

    def check(name):
        actual = next(names, None)
        if actual != name:
            raise ValueError(f"expected {name}, got {actual}")

    check("split_q80")
    check("split_q80")
    records = []
    for rows in ROWS:
        fused = rows >= 1024
        for depth in DEPTHS:
            for _ in range(6):
                check("quantize_q81")
                check("q81_checked_ids")
                check("q81_routes")
                for i in range(depth):
                    if i:
                        check("pack_grouped_rows")
                    check("q81_grouped_sum" if i == depth - 1 and fused else "q81_grouped")
                if not fused:
                    check("reduce_sum")
            records.append((rows, depth, "fused" if fused else "ordered"))
    if next(names, None):
        raise ValueError("extra kernels")
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "depth", "mode"))
        writer.writerows(records)


def results(directory, history):
    def times(path):
        return {(r, d): m["sum"][0] for r, d, m in measurements(path, reduced=True)}

    ordered, fused = (times(history / f"grouped-pr{n}") for n in (62, 63))
    current = times(directory)
    with (directory / "dispatch.csv").open() as f:
        for row in csv.DictReader(f):
            key = int(row["rows"]), int(row["depth"])
            yield (*key, row["mode"], ordered[key], fused[key], current.pop(key))
    if current:
        raise ValueError("incomplete dispatch table")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.trace:
        dispatch(args.trace, args.directory / "dispatch.csv")
        extract(args.trace, args.directory / "copies.csv")
    print("| Rows | Stages | Reduction | #62 ms | #63 ms | #64 ms | vs #62 | vs #63 |")
    print("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for r, n, mode, a, b, c in results(args.directory, Path(__file__).parent / "history"):
        print(f"| {r} | {n} | {mode} | {a:.3f} | {b:.3f} | {c:.3f} | {c/a-1:+.2%} | {c/b-1:+.2%} |")
