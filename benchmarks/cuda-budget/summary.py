"""Summarize the CUDA budget example's CSV on stdin as Markdown."""

import csv
import math
import sys
from collections import defaultdict
from statistics import median

groups = defaultdict(list)
for row in csv.DictReader(sys.stdin):
    groups[int(row["rows"]), int(row["budget_bytes"])].append(row)

if not groups:
    sys.exit("No samples")

print("| Rows | Budget KiB | GPU ops | H→D KiB | D→H KiB | Median ms | p95 ms | CPU / median |")
print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for (rows, budget), samples in sorted(groups.items()):
    counts = {(s["gpu_ops"], int(s["h2d_bytes"]), int(s["d2h_bytes"])) for s in samples}
    if len(counts) != 1:
        sys.exit(f"Inconsistent placement for {rows} rows and {budget} bytes")
    ops, up, down = counts.pop()
    times = sorted(int(s["elapsed_ns"]) / 1e6 for s in samples)
    mid = median(times)
    p95 = times[math.ceil(len(times) * 0.95) - 1]
    if budget == 0:
        baseline = mid
    elif (rows, 0) not in groups:
        sys.exit(f"No CPU baseline for {rows} rows")
    print(f"| {rows} | {budget/1024:g} | {ops} | {up/1024:g} | {down/1024:g} "
          f"| {mid:.3f} | {p95:.3f} | {baseline/mid:.2f}× |")
