"""Compare guarded placement with saved #108 and #110 timings."""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from fusion_cost import case, extract, history, read, times
from fusion_variance import launches


def sweep(folder):
    runs = [times(folder / f"cost{i}.csv") for i in ("", "2", "3")]
    assert runs[0].keys() == runs[1].keys() == runs[2].keys()
    for k in runs[0]:
        peak, = {r[k][1] for r in runs}
        plan, = {r[k][2] for r in runs}
        yield k, (median(r[k][0] for r in runs), peak, plan)


def decision(c):
    pairs = [tuple(map(int, v.split(":"))) for v in c["pairs_ns"].split("|")]
    cpu = list(map(int, c["cpu_trials_ns"].split("|")))
    assert len(cpu) == len(pairs) == 20
    base = int(c["incumbent_fused"] == "true")
    switch = sum(100*p[1-base] < 95*p[base] for p in pairs) >= 15
    variant = base ^ switch
    wins = sum(100*p[variant] < 95*t for p, t in zip(pairs, cpu))
    gpu = ("Separate", "Fused")[variant]
    estimate = sum(int(c[f]) for f in (gpu.lower()+"_ns", "download_ns"))
    estimate += int(c["uploads_ns"].split(":")[0])
    return (gpu if wins >= 15 else "Cpu"), wins, (gpu if estimate < int(c["cpu_ns"]) else "Cpu")


def seed(source, previous):
    """Use the previous GPU selection as incumbent, keeping fresh samples."""
    prior = {case(r): r for r in read(previous)}
    writer = None
    for c in read(source):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=c.keys(), lineterminator="\n")
            writer.writeheader()
        if case(c) in prior:
            old = prior[case(c)]
            base = int(old["incumbent_fused"] == "true")
            pairs = [tuple(map(int, v.split(":"))) for v in old["pairs_ns"].split("|")]
            assert len(pairs) == 20
            wins = sum(100*p[1-base] < 95*p[base] for p in pairs)
            c["incumbent_fused"] = str(bool(base ^ (wins >= 15))).lower()
        writer.writerow(c)


def report(folder):
    old, last = history / "fusion-cost", history / "fusion-variance"
    tables = times(old / "cost.csv"), dict(sweep(last)), dict(sweep(folder))
    traces = [launches(f) for f in (old, last, folder)]
    changes = [[], []]
    counts, peaks, choices = [0]*3, [0]*3, Counter()
    calibration = {case(r): r for r in read(folder / "calibration.csv")}
    assert len(calibration) == 80 and all(t.keys() == calibration.keys() for t in tables)
    print("| Graph | Shape | Rows | Plan | GPU wins / 20 | Median µs | Saved vs #108 | Saved vs #110 | Launches | Peak bytes |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k, c in calibration.items():
        plan, wins, old_rule = decision(c)
        if old_rule != plan:
            print("placement change on same calibration", k, old_rule, plan, file=sys.stderr)
        times_ns, calls, memory = [], [], []
        for i, (table, trace) in enumerate(zip(tables, traces)):
            ns, peak, mode = table[k]
            assert trace.pop((*k, 0)) > 0
            n = trace.pop((*k, 1), 0)
            expected = {"Cpu": 0, "Fused": 1, "Separate": {"sum": 3, "map": 4}.get(k[0], 2)}
            assert n == expected[mode]
            if i == 2:
                assert plan == mode
                if mode != "Cpu":
                    assert peak == int(c[mode.lower()+"_peak"])
            counts[i] += n
            peaks[i] = max(peak, peaks[i])
            times_ns.append(ns)
            calls.append(n)
            memory.append(peak)
        choices[plan] += 1
        for i in range(2):
            changes[i].append(1 - times_ns[2]/times_ns[i])
        print(f"| {k[0]} | {k[1]} | {k[2]} | {plan} | {wins} | "
              f"{' / '.join(f'{v/1000:.3f}' for v in times_ns)} | "
              f"{changes[0][-1]:.2%} | {changes[1][-1]:.2%} | "
              f"{' / '.join(map(str, calls))} | {' / '.join(map(str, memory))} |")
    assert not any(traces)
    print(choices, counts, peaks, file=sys.stderr)
    for label, d in zip(("#108", "#110"), changes):
        print(label, sum(v > 0 for v in d), median(d), min(d), file=sys.stderr)


def probe(folder):
    for v in (108, 110):
        groups = defaultdict(list)
        for r in read(folder / f"probe{v}.csv"):
            groups[int(r["offset_bytes"]), int(r["method"])].append(int(r["elapsed_ns"]))
        assert len(groups) == 8 and all(len(x) == 372 for x in groups.values())
        print(v, {k: median(x) for k, x in sorted(groups.items())}, file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--seed":
        seed(Path(sys.argv[2]), Path(sys.argv[3]))
        sys.exit()
    directory = history / "placement-variance"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        extract(directory)
    report(directory)
    probe(history / "placement-variance")
