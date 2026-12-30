"""Replay paired CPU/CUDA branch runs. Pass a raw directory to extract Nsight."""
import csv
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from regions import read

FIELDS = "graph rows cpu_k gpu_k n overlap".split()


def key(row):
    return tuple(row[name] for name in FIELDS)


def extract(folder):
    with sqlite3.connect((folder / "branch.sqlite").as_uri()+"?mode=ro", uri=True) as db:
        events = iter(db.execute("""
            SELECT start,end,0,0,correlationId,value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id
            UNION ALL
            SELECT start,end,copyKind,bytes,correlationId,'' FROM CUPTI_ACTIVITY_KIND_MEMCPY
            ORDER BY 1
        """).fetchall())
        api = db.execute("""
            SELECT start,end,correlationId,value FROM CUPTI_ACTIVITY_KIND_RUNTIME k
            JOIN StringIds s ON k.nameId=s.id ORDER BY start
        """).fetchall()
    launches = {v[2]: i for i, v in enumerate(api) if "LaunchKernel" in v[3]}
    with (folder / "trace.log").open() as log, (folder / "activity.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS + "h2d d2h gemm_ns host_gap_ns concurrent_ns kernels".split())
        for r in csv.DictReader(l for l in log if l.startswith(("graph,", "fork,", "join,"))):
            rows, n, k = (int(r[name]) for name in ("rows", "n", "gpu_k"))
            size = rows*n*4
            up = down = 0
            kernels = []
            while down < size:
                start, end, kind, count, corr, name = next(events)
                if kind == 1:
                    up += count
                elif kind == 2:
                    down += count
                else:
                    assert kind == 0
                    kernels.append((start, end, corr, name))
            join = r["graph"] == "join"
            cold = r["trial"] == r["overlap"] == "0"
            assert up == rows*k*4 + join*size + cold*k*n*4 and down == size
            assert len(kernels) == 1 + join
            if r["trial"] == "0":
                continue
            start, end, corr, _ = kernels[0]
            # The input is released after submitting GEMM. CPU work lies
            # between its final event destruction and the next CUDA call.
            i = launches[corr] + 1
            while api[i][3].startswith(("cuCtxSetCurrent", "cuMemFreeAsync", "cuEventDestroy")):
                i += 1
            assert "EventDestroy" in api[i-1][3]
            left, right = api[i-1][1], api[i][0]
            concurrent = max(0, min(end, right) - max(start, left))
            writer.writerow([*key(r), up, down, end-start, right-left, concurrent,
                             " ".join(x[3] for x in kernels)])
    assert next(events, None) is None


def report(folder):
    activity = {key(r): r for r in read(folder, "activity")}
    assert len(activity) == 24
    runs = defaultdict(list)
    peaks = {}
    for i in range(1, 4):
        groups = defaultdict(dict)
        for r in read(folder, f"branch{i}"):
            k = key(r)
            assert float(r["max_error"]) >= 0 and int(r["elapsed_ns"]) > 0
            assert peaks.setdefault(k[:-1], r["peak_bytes"]) == r["peak_bytes"]
            assert int(r["trial"]) not in groups[k]
            groups[k][int(r["trial"])] = int(r["elapsed_ns"])
        assert groups.keys() == activity.keys()
        for k, values in groups.items():
            assert sorted(values) == list(range(4, 25))
            runs[k].append(median(values.values()))
    print("| Graph | Rows | CPU K / GPU K / N | Graph / scheduled µs | Saved | Launches | H2D / D2H bytes | GPU peak bytes | Concurrent µs |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    savings = []
    for case, peak in peaks.items():
        a, b = [activity[(*case, mode)] for mode in "01"]
        assert all(a[f] == b[f] for f in ("kernels", "h2d", "d2h"))
        old, new = [median(runs[(*case, mode)]) for mode in "01"]
        savings.append(1-new/old)
        graph, rows, cpu, gpu, n = case
        print(f"| {graph} | {rows} | {cpu} / {gpu} / {n} | {old/1000:.3f} / {new/1000:.3f} "
              f"| {savings[-1]:.2%} | {len(a['kernels'].split())} | {a['h2d']} / {a['d2h']} "
              f"| {peak} | {int(b['concurrent_ns'])/1000:.3f} |")
    print("faster", sum(x > 0 for x in savings), "median", median(savings),
          "range", min(savings), max(savings), file=sys.stderr)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "history" / "branch-overlap"
    if len(sys.argv) > 1:
        root = Path(sys.argv[1]).resolve()
        extract(root)
    report(root)
