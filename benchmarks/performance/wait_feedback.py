"""Compare live feedback with archived mixed-session policies."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from mixed_matmul import history, read, results

archive = history / "wait-feedback"


def metrics(folder, name):
    data = results(folder, name)
    times = defaultdict(list)
    shared = changed = total = 0
    dispatch, gaps = [], []
    for run in range(1, 5):
        for key, calls in read(folder, name+str(run), 11).items():
            for r in calls:
                if r["trial"] < 2:
                    continue
                times[key, r["session"]%2].append(r["end"]-r["start"])
                if name == "feedback":
                    total += 1
                    shared += r["cpu"] > 0
                    changed += r["planned"] != r["cpu"]
                    if r["cpu"]:
                        dispatch.append(r["dispatch"])
                        gaps.append(r["wait_cpu"] + r["wait_device"])
                    assert r["wait_cpu"] * r["wait_device"] == 0
                    assert 0 <= r["dispatch"] <= r["end"]-r["start"]
                    assert r["wait_cpu"]+r["wait_device"] <= r["end"]-r["start"]
    if total:
        print("total, shared, adjusted", total, shared, changed, file=sys.stderr)
        if gaps:
            print("median dispatch and gap ns", median(dispatch), median(gaps), file=sys.stderr)
    for key in data:
        tails = []
        for job in (0, 1):
            ns = sorted(times[key, job])
            assert len(ns) == key[0]*18
            tails.append(ns[math.ceil(.95*len(ns))-1]/1e6)
        data[key] = (*data[key], *tails)
    return data


def report(folder):
    old = metrics(history / "mixed-matmul" / "evaluation", "mixed")
    with (archive / "fair-summary.csv").open() as f:
        fair = {tuple(map(int, row[:3])): tuple(map(float, row[3:]))
                for row in list(csv.reader(f))[1:]}
    new = metrics(folder, "feedback")
    assert new.keys() == old.keys() == fair.keys()
    for label, ref in (("#133", old), ("#134", fair)):
        for width in (2, 4, 8, None):
            keys = [k for k in new if width is None or k[0] == width]
            rates = [100*(new[k][0]/ref[k][0]-1) for k in keys]
            tails = [100*(new[k][i]/ref[k][i]-1) for k in keys for i in (9,10)]
            print(label, width, "rate median/min/max", *(round(f(rates),2) for f in (median,min,max)),
                  "p95 median/min/max", *(round(f(tails),2) for f in (median,min,max)),
                  "improved", sum(v<0 for v in tails), file=sys.stderr)
    for title, columns, names in [
        ("Throughput and latency", [0,1,2,9,10], "Calls/s | p50 ms | p95 ms | A p95 ms | B p95 ms"),
        ("Placement and GPU activity", [3,4,5,6,7,8], "CPU A % | CPU B % | DMA MiB | GPU peak MiB | Panels MiB | Active %"),
    ]:
        print(f"\n#### {title}\n")
        print(f"| Sessions | Pair | Budget | {names} |")
        print("| ---: | ---: | --- |" + " ---: |"*len(columns))
        for key in sorted(old):
            width, pair, room = key
            cells = []
            for i in columns:
                digits = 1 if i in (0,3,4,8) else 3 if i == 6 else 2
                values = [f"{d[key][i]:.{digits}f}" for d in (old, fair, new)]
                cells.append(values[0] if len(set(values)) == 1 else " / ".join(values))
            print(f"| {width} | {pair+1} | {['Low','High'][room]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summarize-fair"]:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow("sessions,pair,room,rate,p50,p95,cpu_a,cpu_b,dma,peak,panels,active,p95_a,p95_b".split(","))
        for key, values in sorted(metrics(Path(sys.argv[2]), "fair").items()):
            writer.writerow((*key, *values))
    else:
        report(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else archive)
