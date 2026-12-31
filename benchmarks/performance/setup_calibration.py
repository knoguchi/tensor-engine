"""Append fresh-process CPU setup costs to warm sharing calibration."""
import csv
import sys
from collections import defaultdict
from statistics import median

starts = []
packs = defaultdict(list)
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        starts.append(int(row["start_ns"]))
        packs[row["k"], row["n"]].append(int(row["pack_ns"]))
print("start", round(median(starts)))
for shape, times in packs.items():
    print("pack", *shape, round(median(times)))
