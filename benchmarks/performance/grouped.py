"""Summarize the grouped example and optionally extract its Nsight Systems trace."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

ROWS = (128, 512, 1024, 2048, 4096)
MODES = ("selected", "grouped", "resident")
KERNELS = {
    "selected": ("quantize", "rows_q8"),
    "grouped": ("split_q80", "quantize_q81", "q81_routes", "q81_grouped"),
    "resident": ("quantize_q81", "q81_routes", "q81_grouped"),
}


def extract(path, output):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        launches = iter(db.execute("""
            SELECT s.value, k.end - k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName = s.id ORDER BY k.start
        """).fetchall())
    records = []

    def take(expected):
        kernel, ns = next(launches, (None, None))
        if kernel != expected:
            raise ValueError(f"expected {expected}, found {kernel}")
        return ns

    take("split_q80")  # one reusable bank before all cases
    for rows in ROWS:
        for iteration in range(6):
            for j in range(3):
                mode = MODES[(iteration + j) % 3]
                for name in KERNELS[mode]:
                    ns = take(name)
                    if iteration:
                        records.append((rows, iteration, mode, name, ns))
    if next(launches, None):
        raise ValueError("unexpected extra launches")
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "iteration", "mode", "kernel", "elapsed_ns"))
        writer.writerows(records)


def read(path):
    values = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (int(row["rows"]), row["mode"], row.get("kernel"), int(row["iteration"]))
            if key in values or int(row["elapsed_ns"]) <= 0:
                raise ValueError(f"invalid sample {key}")
            values[key] = int(row["elapsed_ns"])
    return values


def summary(directory):
    wall = read(directory / "grouped.csv")
    gpu = read(directory / "kernels.csv")
    results = []
    for rows in ROWS:
        def ms(samples, mode, kernel=None):
            return median(samples.pop((rows, mode, kernel, i)) for i in range(1, 6)) / 1e6

        selected, grouped, resident = (ms(wall, mode) for mode in MODES)
        kernels = {(mode, name): ms(gpu, mode, name)
                   for mode in MODES for name in KERNELS[mode]}
        results.append((rows, selected, grouped, resident, kernels["selected", "rows_q8"],
                        kernels["grouped", "q81_grouped"], kernels["grouped", "q81_routes"]))
    if wall or gpu:
        raise ValueError("unexpected samples")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.trace:
        extract(args.trace, args.directory / "kernels.csv")
    print("| Rows | Selected ms | Grouped ms | Resident ms | Selected kernel ms | Grouped kernel ms | Routes ms |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rows, *rates in summary(args.directory):
        print(f"| {rows} | " + " | ".join(f"{v:.4f}" for v in rates) + " |")
