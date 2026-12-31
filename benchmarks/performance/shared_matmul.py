"""Compare CPU/device row sharing with the archived #127 pipeline."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from tile_cost import collect, history
from tile_pipeline import activity


def shared_runs(folder):
    times = defaultdict(list)
    rows = {}
    counters = {}
    for run in (1, 2, 3):
        path = folder / f"tiles{run}.csv"
        samples = defaultdict(dict)
        with (path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
            for row in csv.DictReader(f):
                key = tuple(int(row[k]) for k in ("k", "n", "m", "budget"))
                k, n, m, budget = key
                trial, cpu = int(row["trial"]), int(row["cpu_rows"])
                assert trial not in samples[key] and float(row["error"]) == 0
                assert rows.setdefault(key, cpu) == cpu and 0 <= cpu < m
                samples[key][trial] = int(row["ns"])
                values = tuple(int(row[k]) for k in ("peak", "h2d", "d2h"))
                assert counters.setdefault(key, values) == values
                peak, up, down = values
                assert 0 < peak <= budget and up >= 4*k*(m-cpu+n) and down == 4*(m-cpu)*n
        for key, trials in samples.items():
            assert set(trials) == set(range(2, 11)) and min(trials.values()) > 0
            times[key].append(median(trials.values()))
    assert len(times) == 18 and all(len(v) == 3 for v in times.values())
    return rows, {key: (median(v)/1e6, counters[key]) for key, v in times.items()}


def report(folder):
    baseline = history / "tile-pipeline"
    old = collect(baseline)
    rows, new = shared_runs(folder)
    prev = activity(baseline, "pipe", old)
    now = activity(folder, "shared", new)
    print("| K×N | M | Budget MiB | CPU / GPU rows | Time ms | Saved | H2D MiB | D2H MiB | Peak MiB | Kernel active % | DMA overlap % |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in sorted(old):
        k, n, m, budget = key
        before, a = old[key]
        after, b = new[key]
        cpu = rows[key]
        if not cpu:
            assert a == b
        metrics = " | ".join(" / ".join(f"{x/2**20:.4f}".rstrip("0").rstrip(".")
                             for x in dict.fromkeys((a[i], b[i]))) for i in (1, 2, 0))
        util = " | ".join(f"{prev[key][i]:.2f} / {now[key][i]:.2f}" for i in (1, 0))
        print(f"| {k}×{n} | {m} | {budget/2**20:g} | {cpu} / {m-cpu} | {before:.3f} / {after:.3f} | "
              f"{100*(1-after/before):.2f}% | {metrics} | {util} |")


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else history / "shared-matmul")
