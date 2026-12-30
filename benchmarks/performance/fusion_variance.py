"""Check paired calibration, three independent timing sweeps and Nsight counts."""
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from fusion_cost import case, extract, history, key, read, times


def launches(folder):
    return {key(r): len(r["kernels"].split()) for r in read(folder / "kernels.csv")}


def decision(c):
    pairs = [tuple(map(int, v.split(":"))) for v in c["pairs_ns"].split("|")]
    assert len(pairs) == 20
    base = int(c["incumbent_fused"] == "true")
    wins = sum(100*p[1-base] < 95*p[base] for p in pairs)
    gpu = ["Separate", "Fused"][base ^ (wins >= 15)]
    io = int(c["uploads_ns"].split(":")[0]) + int(c["download_ns"])
    if int(c["cpu_ns"]) <= io + int(c[gpu.lower() + "_ns"]):
        return "Cpu", wins
    return gpu, wins


def report(folder):
    old = history / "fusion-cost"
    original = history / "matmul-epilogue"
    prices = {case(r): r for r in read(folder / "calibration.csv")}
    auto = times(original / "epilogue.csv", 2)
    prior = times(old / "cost.csv")
    runs = [times(folder / f"cost{i}.csv") for i in ("", "2", "3")]
    counts, previous, default = launches(folder), launches(old), launches(original)
    assert all(r.keys() == prices.keys() == prior.keys() for r in runs)
    assert len(prior) == 80 and len(auto) == 50
    totals = {name: [] for name in ("#106", "#108", "expressions", "projections")}
    print("| Graph | Shape | Rows | Plan | Wins / 20 | Median µs | Saved vs #106 | Saved vs #108 | Launches | Peak bytes |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k, c in prices.items():
        choice, wins = decision(c)
        samples = [r[k][0] for r in runs]
        elapsed = median(samples)
        peak, = {r[k][1] for r in runs}
        assert all(r[k][2] == choice for r in runs)
        assert counts.pop((*k, 0)) > 0
        n = 0
        if choice != "Cpu":
            n = counts.pop((*k, 1))
            assert peak == int(c[choice.lower() + "_peak"])
            assert n == (1 if choice == "Fused" else {"map": 4, "sum": 3}.get(k[0], 2))
        before, retained, plan = prior[k]
        last = previous.get((*k, 1), 0)
        assert (last == 0) == (plan == "Cpu")
        saved = 1 - elapsed / before
        row = (saved, last, n, retained, peak, choice)
        totals["#108"].append(row)
        totals["projections" if k in auto else "expressions"].append(row)
        us, kernels, memory = [before, elapsed], [last, n], [retained, peak]
        delta = "—"
        if k in auto:
            t, p, _ = auto[k]
            m = default[(*k, 2)]
            totals["#106"].append((1-elapsed/t, m, n, p, peak, choice))
            us.insert(0, t)
            kernels.insert(0, m)
            memory.insert(0, p)
            delta = f"{1-elapsed/t:.2%}"
        print(f"| {k[0]} | {k[1]} | {k[2]} | {choice} | {wins} | "
              f"{' / '.join(f'{v/1000:.3f}' for v in us)} | {delta} | {saved:.2%} | "
              f"{' / '.join(map(str, kernels))} | {' / '.join(map(str, memory))} |")
    assert not counts
    for label, rows in totals.items():
        d, a, b, p, q, choices = zip(*rows)
        print(label, "faster", sum(x > 0 for x in d), "median", median(d), "worst", min(d),
              "launches", sum(a), sum(b), "peak", max(p), max(q), Counter(choices), file=sys.stderr)


if __name__ == "__main__":
    directory = history / "fusion-variance"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        extract(directory)
    report(directory)
