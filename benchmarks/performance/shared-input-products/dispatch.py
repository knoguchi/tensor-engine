"""Extract the pre-change CUDA submission trace and estimate dispatch cost."""

import csv
import gzip
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
trace = root / "kernels.csv.gz"
if len(sys.argv) == 2:
    with sqlite3.connect(
        Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        events = db.execute("""
        SELECT s.value, k.start,k.end-k.start FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds a ON r.nameId=a.id
        LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON r.correlationId=k.correlationId
        LEFT JOIN StringIds s ON s.id=k.shortName
        WHERE k.start IS NOT NULL OR a.value='cuStreamSynchronize'
        ORDER BY r.start
        """)
        groups = []
        block = []
        for name, start, duration in events:
            if name:
                block.append((name, start, duration))
            elif block:
                groups.append(block)
                block = []
    if block or len(groups) != 864:
        raise ValueError("incomplete run")
    with gzip.open(trace, "wt") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["submission", "kernel", "relative_ns", "duration_ns"])
        for i, group in enumerate(groups):
            for name, start, duration in group:
                writer.writerow([i, name, start - group[0][1], duration])
else:
    groups = []
    block = []
    with gzip.open(trace, "rt") as f:
        for row in csv.DictReader(f):
            index = int(row["submission"])
            if index == len(groups):
                groups.append([])
            groups[index].append(
                (row["kernel"], int(row["relative_ns"]), int(row["duration_ns"]))
            )
if len(groups) != 864 or block:
    raise ValueError("expected eight configurations with 54 pairs")
intervals = []
summary = defaultdict(list)
for i, block in enumerate(groups):
    case, step = divmod(i, 108)
    trial, order = divmod(step, 2)
    if trial < 4:
        continue
    combined = (trial % 2) ^ order
    left = case % 4 < 2
    packed = case % 2 == 0
    products = [j for j, (name, _, _) in enumerate(block) if "gemm" in name]
    if len(products) != (1 if combined else 3):
        raise ValueError((case, trial, block))
    times = [0] * 4
    for j, (name, start, duration) in enumerate(block):
        if j in products:
            times[0] += duration
        else:
            if name != "strided_map":
                raise ValueError(name)
            if j and block[j - 1][0] == name:
                intervals.append(start - block[j - 1][1])
            if combined and j < products[0]:
                times[1] += duration
            elif j == products[0] + (1 if not combined or left else 3):
                times[3] += duration
            else:
                times[2] += duration
    summary[left, packed, 128 if case < 4 else 512, combined, len(block)].append(times)

with (root / "profile.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "weights_left",
            "packed",
            "k",
            "combined",
            "launches",
            "gemm_ns",
            "pack_ns",
            "slice_ns",
            "abs_ns",
        ]
    )
    for key, values in summary.items():
        if len(values) != 50:
            raise ValueError(key)
        writer.writerow([*key, *map(median, zip(*values))])

rates = defaultdict(list)
with (root.parent / "history/costs-pr81/trace.csv").open() as f:
    for r in csv.DictReader(f):
        if r["op"] == "matmul":
            m, k, n = map(int, (r["rows"], r["k"], r["n"]))
            rates[m, k, n].append(int(r["kernel_ns"]))
rate = median(
    4 * k * extent / median(samples)
    for (m, k, n), samples in rates.items()
    for extent in (m, n)
)
print(
    "map spacing ns",
    median(intervals),
    "activation bytes/ns",
    rate,
    "dispatch bytes",
    round(median(intervals) * rate),
)
