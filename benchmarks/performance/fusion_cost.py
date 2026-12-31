"""Compare cost-selected graph execution against saved #94 and #106 policies."""
import csv
import gzip
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from fusion import extract, key

history = Path(__file__).resolve().parent / "history"


def read(path):
    if path.exists():
        stream = path.open()
    else:
        stream = gzip.open(str(path) + ".gz", "rt")
    with stream:
        yield from csv.DictReader(stream)


def case(row):
    return row["graph"], row["shape"], int(row["rows"])


def times(path, mode=None):
    groups = defaultdict(list)
    for row in read(path):
        if mode is None or int(row["fused"]) == mode:
            groups[case(row)].append(row)
    result = {}
    for k, samples in groups.items():
        assert sorted(int(s["trial"]) for s in samples) == list(range(1, 22))
        assert all(math.isfinite(float(s["max_error"])) for s in samples)
        choice, = {s.get("choice") for s in samples}
        peak, = {int(s["peak_bytes"]) for s in samples}
        result[k] = median(int(s["elapsed_ns"]) for s in samples), peak, choice
    return result


def report(folder):
    current = times(folder / "cost.csv")
    # In this trace 0 is the cache prime and 1 the measured GPU call.
    # CPU calls have neither kernels nor a result download.
    traces = {key(r): r["kernels"].split() for r in read(folder / "kernels.csv")}
    costs = {case(r): r for r in read(folder / "calibration.csv")}
    print("| Graph | Shape | Rows | Plan | Median µs | Time saved | Launches | Peak bytes |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for base, filename, mode in [("graph-pr94", "fusion.csv", 1), ("matmul-epilogue", "epilogue.csv", 2)]:
        prior = times(history / base / filename, mode)
        launches = {key(r): len(r["kernels"].split()) for r in read(history / base / "kernels.csv")}
        changes, counts, peaks, choices = [], [0, 0], [0, 0], Counter()
        for k, (before, old_peak, _) in prior.items():
            elapsed, peak, plan = current.pop(k)
            c = costs.pop(k)
            io = int(c["uploads_ns"].split(":")[0]) + int(c["download_ns"])
            assert plan == min({"Cpu": int(c["cpu_ns"]), "Separate": io + int(c["separate_ns"]),
                                "Fused": io + int(c["fused_ns"])}.items(), key=lambda p: p[1])[0]
            assert traces.pop((*k, 0))
            n = launches[(*k, mode)]
            m = 0
            if plan != "Cpu":
                m = len(traces.pop((*k, 1)))
                assert m == launches[(*k, int(plan == "Fused"))], k
                assert peak == int(c[plan.lower() + "_peak"]), k
            counts[0] += n
            counts[1] += m
            peaks[0] = max(peaks[0], old_peak)
            peaks[1] = max(peaks[1], peak)
            changes.append(1 - elapsed / before)
            choices[plan] += 1
            print(f"| {k[0]} | {k[1]} | {k[2]} | {plan} | {before/1000:.3f} / {elapsed/1000:.3f} "
                  f"| {changes[-1]:.2%} | {n} / {m} | {old_peak} / {peak} |")
        print(base, choices, "faster", sum(v > 0 for v in changes), "median", median(changes),
              "launches", counts, "max peak", peaks, file=sys.stderr)
    assert not current and not costs and not traces


if __name__ == "__main__":
    directory = history / "fusion-cost"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        extract(directory)
    report(directory)
