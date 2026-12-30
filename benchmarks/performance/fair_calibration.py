"""Attach per-session call samples to the #133 validated workload sets."""
import csv
import gzip
import sys
from collections import defaultdict

from tile_cost import history

samples = defaultdict(lambda: defaultdict(list))
for path in sorted((history / "mixed-matmul").glob("train*.csv.gz")):
    with gzip.open(path, "rt") as f:
        groups = defaultdict(list)
        for row in csv.DictReader(f):
            r = {k: int(v) for k, v in row.items()}
            if r["trial"] >= 2:
                groups[r["sessions"], r["pair"], r["room"], r["probe"]].append(r)
    for (width, _, _, _), calls in groups.items():
        jobs = sorted(set(tuple(r[k] for k in ("m","k","n","budget","cpu")) for r in calls))
        assert len(jobs) == 2
        group = samples[width, *jobs[0], *jobs[1]]
        for r in calls:
            job = tuple(r[k] for k in ("m","k","n","budget","cpu"))
            group[job, r["session"]].append(r["end"]-r["start"])

for line in sys.stdin:
    fields = line.split()
    assert fields[0] == "mix"
    key = tuple(map(int, fields[1:12]))
    group = samples[key]
    assert len(group) == key[0] and all(len(v) == 27 for v in group.values())
    print("fair", *fields[1:], *(t for job in sorted(group) for t in group[job]))
