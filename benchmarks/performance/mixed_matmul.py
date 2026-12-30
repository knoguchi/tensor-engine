"""Replay the mixed-shape contention comparison and verify trace payloads."""
import csv
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from tile_cost import history
from tile_pipeline import intervals, trace


def read(folder, name, count):
    path = folder / (name+".csv")
    groups = defaultdict(list)
    with (path.open() if path.exists() else gzip.open(str(path)+".gz", "rt")) as f:
        for row in csv.DictReader(f):
            r = {k: int(v) for k, v in row.items()}
            assert 0 < r["peak"] <= r["budget"] and r["start"] < r["end"]
            assert r["d2h"] == 4*(r["m"]-r["cpu"])*r["n"]
            groups[r["sessions"], r["pair"], r["room"]].append(r)
    assert len(groups) == 24
    for (width, _, _), calls in groups.items():
        assert {(r["session"], r["trial"]) for r in calls} == {
            (i, j) for i in range(width) for j in range(count)}
        assert len(calls) == width*count
    return groups


def results(folder, mode):
    events = trace(folder, mode)
    active = {}
    for key, calls in read(folder, mode+"-trace", 5).items():
        batch = []
        up = sum(r["h2d"] for r in calls)
        down = sum(r["d2h"] for r in calls)
        while down > 0:
            item = next(events)
            batch.append(item)
            if item[2] == 1:
                up -= item[3]
            elif item[2] == 2:
                down -= item[3]
        assert up == down == 0
        active[key] = intervals(batch)[1]
    assert next(events, None) is None
    rates = defaultdict(list)
    pooled = defaultdict(list)
    for i in range(1, 5):
        for key, calls in read(folder, mode+str(i), 11).items():
            calls = [r for r in calls if r["trial"] >= 2]
            ns = max(r["end"] for r in calls)-min(r["start"] for r in calls)
            rates[key].append(len(calls)*1e9/ns)
            pooled[key].extend(calls)
    out = {}
    for key, calls in pooled.items():
        ms = sorted((r["end"]-r["start"])/1e6 for r in calls)
        cpu = [mean(100*r["cpu"]/r["m"] for r in calls if r["session"]%2 == i)
               for i in range(2)]
        out[key] = (median(rates[key]), median(ms), ms[math.ceil(.95*len(ms))-1],
                    *cpu, mean(r["h2d"]+r["d2h"] for r in calls)/2**20,
                    max(r["peak"] for r in calls)/2**20,
                    max(r["panels"] for r in calls)/2**20, active[key])
    return out


def tails(folder):
    print("| Sessions | Pair | Budget | A p95 ms | B p95 ms |")
    print("| ---: | --- | --- | ---: | ---: |")
    times = defaultdict(list)
    for mode in ("base", "mixed"):
        for run in range(1, 5):
            groups = read(folder, mode+str(run), 11)
            for key, calls in groups.items():
                for r in calls:
                    if r["trial"] >= 2:
                        times[key, mode, r["session"]%2].append((r["end"]-r["start"])/1e6)
    for key in sorted(groups):
        width, pair, room = key
        cells = []
        for job in (0, 1):
            pair_ms = []
            for mode in ("base", "mixed"):
                ms = sorted(times[key, mode, job])
                assert len(ms) == width*18
                pair_ms.append(f"{ms[math.ceil(.95*len(ms))-1]:.2f}")
            cells.append(" / ".join(pair_ms))
        print(f"| {width} | {pair+1} | {['Low','High'][room]} | " + " | ".join(cells) + " |")


def report(folder):
    base, mixed = (results(folder, name) for name in ("base", "mixed"))
    comparison(base, mixed)


def comparison(base, mixed):
    print("| Sessions | Pair | Budget | Calls/s | Change | p50 ms | p95 ms | CPU A % | CPU B % | DMA MiB | GPU peak MiB | Panels MiB | Active % |")
    print("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in sorted(base):
        width, pair, room = key
        a, b = base[key], mixed[key]
        cells = []
        for i, (x, y) in enumerate(zip(a, b)):
            digits = 1 if i in (0, 3, 4, 8) else 3 if i == 6 else 2
            cells.append(" / ".join(dict.fromkeys(f"{v:.{digits}f}" for v in (x, y))))
        cells.insert(1, f"{100*(b[0]/a[0]-1):+.2f}%")
        print(f"| {width} | {pair+1} | {['Low','High'][room]} | " + " | ".join(cells) + " |")
    for width in (2, 4, 8):
        changes = [100*(mixed[k][0]/v[0]-1) for k,v in base.items() if k[0]==width]
        print(width, "median, min, max", median(changes), min(changes), max(changes), file=sys.stderr)


if __name__ == "__main__":
    folder = (Path(sys.argv[1]).resolve() if len(sys.argv)>1 else history / "mixed-matmul" / "evaluation")
    report(folder)
    print("\n#### Tail latency by workload\n")
    tails(folder)
