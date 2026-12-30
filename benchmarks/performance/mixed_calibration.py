"""Convert mixed-session probes to complete, order-independent joint samples."""
import csv
import gzip
import sys
from collections import defaultdict

samples = defaultdict(list)
for path in sys.argv[1:]:
    groups = defaultdict(list)
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for row in csv.DictReader(f):
            r = {k: int(v) for k, v in row.items()}
            if r["trial"] >= 2:
                groups[r["sessions"], r["pair"], r["room"], r["probe"]].append(r)
    assert len(groups) == 96
    for (width, _, _, _), calls in groups.items():
        assert len(calls) == width*9
        jobs = sorted(set(tuple(r[k] for k in ("m","k","n","budget","cpu")) for r in calls))
        assert len(jobs) == 2
        ns = max(r["end"] for r in calls) - min(r["start"] for r in calls)
        samples[width, *jobs[0], *jobs[1]].append(round(ns/9))
assert len(samples) == 96
for key, times in samples.items():
    print("mix", *key, *times)
