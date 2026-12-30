"""Retain profiles that improve median batch throughput on a validation sweep."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def rates(folder, mode):
    runs = defaultdict(list)
    for i in range(1, 5):
        path = folder / f"{mode}{i}.csv"
        groups = defaultdict(list)
        with (path.open() if path.exists() else gzip.open(str(path)+".gz", "rt")) as f:
            for row in csv.DictReader(f):
                r = {k: int(v) for k, v in row.items()}
                if r["trial"] >= 2:
                    groups[r["sessions"], r["pair"], r["room"]].append(r)
        assert len(groups) == 24
        for (width, _, _), calls in groups.items():
            jobs = sorted(set(tuple(r[k] for k in ("m","k","n","budget")) for r in calls))
            assert len(jobs) == 2 and len(calls) == width*9
            ns = max(r["end"] for r in calls) - min(r["start"] for r in calls)
            runs[width, *jobs[0], *jobs[1]].append(len(calls)/ns)
    return {key: median(times) for key, times in runs.items()}


if __name__ == "__main__":
    base, mixed = (rates(Path(sys.argv[1]), name) for name in ("base","mixed"))
    assert base.keys() == mixed.keys()
    for line in sys.stdin:
        fields = line.split()
        assert fields[0] == "mix"
        key = tuple(map(int, fields[1:6]+fields[7:11]))
        if mixed[key] > base[key]:
            print(line, end="")
