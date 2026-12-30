"""Replay contention sweeps and Nsight Systems traces."""
import csv
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from tile_cost import history
from tile_pipeline import intervals, trace


def read(folder, name, cases_expected=32):
    path = folder / (name + ".csv")
    cases = defaultdict(list)
    with (path.open() if path.exists() else gzip.open(str(path)+".gz", "rt")) as f:
        for row in csv.DictReader(f):
            r = {k: int(v) for k, v in row.items()}
            key = tuple(r[k] for k in ("sessions", "m", "k", "n", "budget"))
            assert 0 < r["peak"] <= r["budget"] and r["start"] < r["end"]
            assert r["d2h"] == 4*(r["m"]-r["cpu"])*r["n"]
            cases[key].append(r)
    assert len(cases) == cases_expected
    return cases


def coverage(folder, name):
    events = trace(folder, name)
    busy = {}
    for key, calls in read(folder, name+"-trace").items():
        assert len(calls) == key[0]*5
        batch = []
        up = sum(c["h2d"] for c in calls)
        down = sum(c["d2h"] for c in calls)
        while down > 0:
            item = next(events)
            batch.append(item)
            if item[2] == 1:
                up -= item[3]
            elif item[2] == 2:
                down -= item[3]
        assert up == down == 0, (key, up, down)
        busy[key] = intervals(batch)[1]
    assert next(events, None) is None
    return busy


def results(folder, mode, runs=3):
    busy = coverage(folder, mode)
    samples = defaultdict(list)
    rates = defaultdict(list)
    for i in range(1, runs+1):
        for key, calls in read(folder, mode+str(i)).items():
            calls = [r for r in calls if r["trial"] >= 2]
            assert len(calls) == key[0]*9
            elapsed = max(r["end"] for r in calls)-min(r["start"] for r in calls)
            rates[key].append(1e9*len(calls)/elapsed)
            samples[key].extend(calls)
    out = {}
    for key, calls in samples.items():
        ns = sorted((r["end"]-r["start"])/1e6 for r in calls)
        out[key] = (median(rates[key]), median(ns), ns[math.ceil(.95*len(ns))-1],
                    mean(r["cpu"] for r in calls)*100/key[1],
                    mean(r["h2d"]+r["d2h"] for r in calls)/2**20,
                    max(r["peak"] for r in calls)/2**20,
                    max(r["panels"] for r in calls)/2**20, busy[key])
    return out


def report(folder):
    repeat = (folder / "control1.csv.gz").exists() or (folder / "control1.csv").exists()
    old = results(folder, "control" if repeat else "base", 4 if repeat else 3)
    new = results(folder, "final", 4 if repeat else 3)
    print("| Sessions | M×K×N | MiB | Calls/s | Change | p50 ms | p95 ms | CPU % | DMA MiB | GPU peak MiB | Panels MiB | Kernel active % |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in sorted(old):
        width, m, k, n, budget = key
        a, b = old[key], new[key]
        cells = []
        for i, (x, y) in enumerate(zip(a, b)):
            digits = 1 if i in (0, 3, 7) else 4 if i == 5 else 2
            cells.append(" / ".join(f"{v:.{digits}f}" for v in dict.fromkeys((x, y))))
        cells.insert(1, f"{100*(b[0]/a[0]-1):+.2f}%")
        print(f"| {width} | {m}×{k}×{n} | {budget/2**20:g} | " + " | ".join(cells) + " |")
    for width in (1, 2, 4, 8):
        change = [100*(new[key][0]/a[0]-1) for key, a in old.items() if key[0] == width]
        print(width, "median/min/max throughput change", median(change), min(change), max(change),
              file=sys.stderr)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else history / "matmul-contention")
