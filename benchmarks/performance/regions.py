"""Replay per-root decisions and verify CUDA traffic for warm fork/join calls."""
import csv
import gzip
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def key(r):
    return (r["graph"], *(int(r[k]) for k in ("k", "n", "right_n", "rows", "policy")))


def read(folder, name):
    path = folder / (name + ".csv")
    with (path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
        yield from csv.DictReader(f)


def extract(folder):
    with sqlite3.connect((folder / "kernels.sqlite").as_uri()+"?mode=ro", uri=True) as db:
        events = iter(db.execute("""
            SELECT start,0,value,0 FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id
            UNION ALL
            SELECT start,copyKind,NULL,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            ORDER BY 1
        """).fetchall())
    with (folder / "trace.log").open() as log, (folder / "kernels.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("graph k n right_n rows policy h2d d2h kernels".split())
        for r in csv.DictReader(s for s in log if s.startswith(("graph,", "fork,", "join,"))):
            kind, k, n, m, rows, _ = key(r)
            names, uploads, downloads = [], [], []
            # A logical result can be downloaded in multiple DMA chunks.
            remaining = [4*rows*n] + ([4*rows*m] if kind == "fork" else [])
            while remaining:
                _, direction, name, size = next(events)
                if not direction:
                    names.append(name)
                elif direction == 1:
                    uploads.append(size)
                elif direction == 2:
                    assert 0 < size <= remaining[0]
                    downloads.append(size)
                    remaining[0] -= size
                    if not remaining[0]:
                        remaining.pop(0)
                else:
                    raise ValueError(f"unexpected copy kind {direction}")
            assert sum(downloads) == 4*rows*(n+m if kind == "fork" else n)
            if r["trial"] == "0":
                assert sum(uploads) == 4*(rows*k+k+(k+1)*(n+m))
            else:
                assert uploads == [4*rows*k]
                w.writerow([*key(r), sum(uploads), sum(downloads), " ".join(names)])
    assert next(events, None) is None


def report(folder):
    trials = defaultdict(list)
    for r in read(folder, "pairs"):
        ident = (r["graph"], *(int(r[x]) for x in ("k", "n", "right_n", "rows", "root")))
        trials[ident].append(r)
    samples = defaultdict(list)
    for r in read(folder, "regions"):
        samples[key(r)].append(r)
    cases = defaultdict(dict)
    for r in read(folder, "kernels"):
        ident = key(r)
        kind, k, n, m, rows, policy = ident
        group = samples.pop(ident)
        assert sorted(int(t["trial"]) for t in group) == list(range(1, 22))
        assert all(math.isfinite(float(t["max_error"])) for t in group)
        peak, = {int(t["peak_bytes"]) for t in group}
        ns = median(int(t["elapsed_ns"]) for t in group)
        decisions = []
        for root, name in enumerate(("left", "right")):
            default = rows <= 8 or k <= 64
            if policy:
                pairs = trials.pop((*ident[:-1], root))
                assert [int(p["trial"]) for p in pairs] == list(range(1, 21))
                assert all((p["default"] == "true") == default for p in pairs)
                challenger, incumbent = ("separate", "fused") if default else ("fused", "separate")
                wins = sum(100*int(p[challenger]) < 95*int(p[incumbent]) for p in pairs)
                default ^= wins >= 15
            assert all((t[name] == "true") == default for t in group)
            decisions.append(default)
        kernels = r["kernels"].split()
        # Projection order is stable. The separate plan finishes with an
        # expression kernel even when the cuBLAS product name varies.
        ends = [x in ("gemm_bias", "gemv_bias") for x in kernels
                if x in ("gemm_bias", "gemv_bias", "expression_map", "expression_chain")]
        assert ends == decisions
        h, d = int(r["h2d"]), int(r["d2h"])
        assert h == 4*rows*k and d == 4*rows*(n+m if kind == "fork" else n)
        cases[ident[:-1]][policy] = (ns, len(kernels), peak, h, d, "".join("F" if x else "S" for x in decisions))
    assert not samples and not trials and len(cases) == 50
    print("| Graph | K×N / M | Rows | Plans | Median µs | Saved | Launches | H2D / D2H bytes | Peak bytes |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for group in ("fork", "join", "all"):
        data = []
        for (kind, k, n, m, rows), pair in cases.items():
            if group not in (kind, "all"):
                continue
            a, b = pair[0], pair[1]
            assert a[3:5] == b[3:5]
            delta = 1 - b[0]/a[0]
            data.append((a,b,delta))
            if group != "all":
                print(f"| {kind} | {k}×{n} / {m} | {rows} | {a[5]} → {b[5]} | {a[0]/1000:.3f} / {b[0]/1000:.3f} "
                      f"| {delta:.2%} | {a[1]} / {b[1]} | {a[3]} / {a[4]} | {a[2]} / {b[2]} |")
        changes = [v for a,b,v in data if a[5]!=b[5]]
        print(group, "faster", sum(v>0 for a,b,v in data), "median", median(v for a,b,v in data),
              "changed", changes, "launches, max peak, H2D, D2H",
              [(sum(g[i][1] for g in data),max(g[i][2] for g in data),
                sum(g[i][3] for g in data),sum(g[i][4] for g in data)) for i in (0,1)], file=sys.stderr)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent / "history/regions"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        extract(directory)
    report(directory)
