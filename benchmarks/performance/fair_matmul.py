"""Compare mixed-session fairness against the archived #133 evaluation."""
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from mixed_matmul import comparison, history, read, results


def latencies(folder, mode):
    samples = defaultdict(lambda: defaultdict(list))
    for run in range(1, 5):
        for key, calls in read(folder, mode+str(run), 11).items():
            for r in calls:
                if r["trial"] >= 2:
                    samples[key][r["session"]].append((r["end"]-r["start"])/1e6)
    out = {}
    for key, sessions in samples.items():
        shape = []
        for parity in (0, 1):
            clients = [ts for i, ts in sessions.items() if i%2 == parity]
            assert len(clients) == key[0]//2 and all(len(ts) == 36 for ts in clients)
            ordered = sorted(t for ts in clients for t in ts)
            shape.extend([ordered[math.ceil(.95*len(ordered))-1], max(map(mean, clients))])
        out[key] = shape
    return out


def report(folder):
    old = history / "mixed-matmul" / "evaluation"
    comparison(results(old, "mixed"), results(folder, "fair"))
    a, b = latencies(old, "mixed"), latencies(folder, "fair")
    print("\n#### Session and shape latency\n")
    print("| Sessions | Pair | Budget | A p95 ms | A slowest mean ms | B p95 ms | B slowest mean ms |")
    print("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
    for key in sorted(a):
        width, pair, room = key
        cells = [f"{x:.2f} / {y:.2f}" for x,y in zip(a[key], b[key])]
        print(f"| {width} | {pair+1} | {['Low','High'][room]} | " + " | ".join(cells) + " |")
    for j, label in enumerate(("shape p95", "slowest mean")):
        ratios = [(100*(b[k][i]/a[k][i]-1), k, i) for k in a for i in (j,j+2)]
        print(label, "improved", sum(r<0 for r,_,_ in ratios), "median %",
              median(r for r,_,_ in ratios), "range", min(ratios), max(ratios), file=sys.stderr)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else history / "fair-matmul")
