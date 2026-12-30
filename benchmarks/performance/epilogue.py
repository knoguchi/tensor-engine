"""Validate and join the three projection modes with their Nsight launches."""
import csv
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from fusion import extract, key


def report(folder):
    measurements = defaultdict(list)
    path = folder / "epilogue.csv"
    stream = path.open() if path.exists() else gzip.open(path.with_suffix(".csv.gz"), "rt")
    with stream:
        for row in csv.DictReader(stream):
            measurements[key(row)].append(row)
    cases = defaultdict(dict)
    with (folder / "kernels.csv").open() as trace:
        for row in csv.DictReader(trace):
            graph, shape, rows, mode = key(row)
            assert graph in ("sigmoid", "silu") and mode in (0, 1, 2)
            k, n = map(int, shape.split("x"))
            group = measurements.pop(key(row))
            assert sorted(int(s["trial"]) for s in group) == list(range(1, 22))
            names = row["kernels"].split()
            fused = mode == 1 or (mode == 2 and (rows <= 8 or k <= 64))
            if fused:
                assert names == ["gemv_bias" if rows <= 8 else "gemm_bias"]
            else:
                assert len(names) >= 2 and names[-1].startswith("expression_")
            output = 4 * rows * n
            assert int(row["output_bytes"]) == output
            peak = 4 * (k*n + n + rows*k) + output
            if not fused:
                peak = max(peak, 4 * (k*n + n) + 2 * output)
            for s in group:
                assert int(s["peak_bytes"]) == peak and int(s["output_bytes"]) == output
                assert int(s["elapsed_ns"]) > 0 and math.isfinite(float(s["max_error"]))
            us = median(int(s["elapsed_ns"]) for s in group) / 1000
            cases[graph, shape, rows][mode] = us, len(names), peak
    assert not measurements and len(cases) == 50
    print("| Activation | K×N | Rows | Median µs | Auto savings | Launches | Peak bytes |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for (graph, shape, rows), modes in cases.items():
        a, b, c = (modes[i] for i in range(3))
        print(f"| {graph} | {shape} | {rows} | {a[0]:.3f} / {b[0]:.3f} / {c[0]:.3f} "
              f"| {1-c[0]/a[0]:.1%} | {a[1]} / {b[1]} / {c[1]} | {a[2]} / {b[2]} / {c[2]} |")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        extract(directory)
    else:
        directory = Path(__file__).resolve().parent / "history/matmul-epilogue"
    report(directory)
