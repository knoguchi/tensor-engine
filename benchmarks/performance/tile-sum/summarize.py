"""Summarize timing repetitions by position, then by shape and budget."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

def read(name):
    groups = defaultdict(list)
    with Path(__file__).with_name(name + ".csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["backend"], r["dtype"], int(r["budget"]), int(r["position"]))
            if r["status"] == "ok":
                assert max(int(r[c]) for c in ("host_peak", "gpu_peak")) <= key[2]
            groups[key].append(r)
    for key, rows in groups.items():
        r = rows[0].copy()
        if r["status"] == "ok":
            r["median_ns"] = median(int(x["median_ns"]) for x in rows)
        assert all(all(x[k] == r[k] for k in r if k != "median_ns") for x in rows)
        groups[key] = r
    return groups

base, wide, match = map(read, ("base", "wide", "match"))
assert base.keys() == wide.keys()
print("backend,dtype,budget,mode,tiles,width,exact,cases,us,host_peak,gpu_peak,d2h")
for name, data in (("base",base),("wide",wide),("match",match)):
    shapes = defaultdict(list)
    for (backend, dtype, budget, pos), row in data.items():
        if name == "match":
            old = base[backend, dtype, budget-24, pos]
            assert old["width"] == row["width"] and old["tiles"] == row["tiles"]
        if name != "base":
            assert row["status"] == "ok" and float(row["abs_error"]) == 0
        shapes[backend, dtype, budget].append(row)
    for key, rows in shapes.items():
        assert len(rows) == 3
        r = rows[0]
        if r["status"] != "ok":
            print(*key, name, "", "", "", 3, "", "", "", "", sep=",")
            continue
        us = median(x["median_ns"] for x in rows) / 1000
        exact = sum(float(x["abs_error"]) == 0 for x in rows)
        print(*key, name, r["tiles"], r["width"], exact, len(rows), us,
              r["host_peak"], r["gpu_peak"], r["d2h"], sep=",")
