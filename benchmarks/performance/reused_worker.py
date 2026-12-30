"""Replay the #128 to #129 CPU worker comparison."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from shared_matmul import shared_runs
from tile_cost import history
from tile_pipeline import activity


def worker_stats(folder, rows):
    cold = defaultdict(list)
    peaks = {}
    for run in (1, 2, 3):
        path = folder / f"tiles{run}.csv"
        with (path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
            for row in csv.DictReader(f):
                key = tuple(int(row[k]) for k in ("k", "n", "m", "budget"))
                k, n, _, _ = key
                enabled = int(rows[key] > 0)
                calls = enabled * (int(row["trial"])+1)
                assert int(row["starts"]) == enabled and int(row["calls"]) == calls
                packed = int(rows[key] >= 12)
                assert int(row["packs"]) == packed
                assert int(row["hits"]) == packed * (calls-1)
                peak = int(row["host_peak"])
                assert peaks.setdefault(key, peak) == peak == packed*k*n*4
                if int(row["trial"]) == 2:
                    cold[key].append(int(row["cold_ns"]))
    return peaks, cold


def report(folder):
    baseline = history / "shared-matmul"
    old_rows, old = shared_runs(baseline)
    rows, new = shared_runs(folder)
    peaks, cold = worker_stats(folder, rows)
    prev = activity(baseline, "shared", old)
    now = activity(folder, "reuse", new)
    print("| K×N | M | Budget MiB | CPU rows | Time ms | Saved | H2D MiB | D2H MiB | GPU peak MiB | Packed MiB | Kernel active % | DMA overlap % |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in sorted(old):
        k, n, m, budget = key
        before, a = old[key]
        after, b = new[key]
        if rows[key]:
            print(key, "CPU %", old_rows[key]*100/m, rows[key]*100/m,
                  "first profiled ms", median(cold[key])/1e6, file=sys.stderr)
        if not rows[key] and not old_rows[key]:
            assert a == b
        metrics = " | ".join(" / ".join(f"{x/2**20:.4f}".rstrip("0").rstrip(".")
                             for x in dict.fromkeys((a[i], b[i]))) for i in (1, 2, 0))
        util = " | ".join(f"{prev[key][i]:.2f} / {now[key][i]:.2f}" for i in (1, 0))
        print(f"| {k}×{n} | {m} | {budget/2**20:g} | {old_rows[key]} / {rows[key]} | "
              f"{before:.3f} / {after:.3f} | {100*(1-after/before):.2f}% | {metrics} | "
              f"{peaks[key]/2**20:g} | {util} |")


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else history / "reused-worker")
