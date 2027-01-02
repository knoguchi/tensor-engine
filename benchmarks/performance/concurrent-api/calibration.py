"""Convert saved cost measurements to a C ABI placement table."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

costs = json.loads(Path(sys.argv[1]).read_text())["costs"]
uploads = defaultdict(list)
downloads = defaultdict(list)
print("# Float32 contiguous on black. Nanoseconds from archived #81 medians.")
for cost in costs:
    times = cost["wall_ns"]
    kind = cost["op"]
    if kind not in {"matmul", "add", "mul", "exp", "sum", "softmax"}:
        continue
    name = "sum" if kind == "sum" else kind
    cpu, gpu = (times[k]["p50"] for k in ("cpu", "resident"))
    if cpu and gpu:
        print("op", name, cost["rows"], cost["k"], cost["n"], cpu, gpu)
    for size, direction in (("x_bytes", "x_upload"), ("rhs_bytes", "rhs_upload")):
        if cost[size] and times[direction]["p50"]:
            uploads[cost[size]].append(times[direction]["p50"])
    downloads[cost["out_bytes"]].append(times["download"]["p50"])
for direction, entries in (("upload", uploads), ("download", downloads)):
    for size, samples in sorted(entries.items()):
        print(direction, size, round(median(samples)))
