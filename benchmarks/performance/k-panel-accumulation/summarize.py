"""Summarize the paired CPU, host-merge and device-merge measurements."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).parent
rows = defaultdict(list)
for backend in ("metal", "cuda"):
    with (root / f"{backend}.csv").open() as file:
        for row in csv.DictReader(file):
            key = (backend, row["weight"], *map(int, (row["m"], row["k"], row["n"])))
            rows[(*key, int(row["budget"]), row["mode"])].append(row)

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(("backend", "weight", "m", "k", "n", "budget_kib", "cpu_ms",
                 "host_ms", "device_ms", "speedup", "h2d_bytes", "host_d2h_bytes",
                 "device_d2h_bytes", "device_adds", "peak_bytes",
                 "host_max_abs", "device_max_abs"))

def constant(group, field):
    values = {int(r[field]) for r in group}
    if len(values) != 1:
        raise ValueError(f"unstable {field}: {values}")
    return values.pop()


for key, host in rows.items():
    *shape, budget, mode = key
    if mode != "host":
        continue
    gpu = rows[(*shape, budget, "resident")]
    cpu = rows[(*shape, 0, "cpu")]
    assert len(host) == len(gpu) == len(cpu) == 5
    assert all(int(r["cpu_steps"]) == 1 and int(r["gpu_steps"]) == 0 for r in cpu)
    assert all(int(r["cpu_steps"]) == 0 and int(r["gpu_steps"]) == 1
               and int(r["stream_steps"]) == 1 for r in host + gpu)
    times = [median(int(r["ns"]) for r in batch) for batch in (cpu, host, gpu)]
    traffic = [constant(batch, field) for batch, field in (
        (host + gpu, "h2d"), (host, "d2h"), (gpu, "d2h"),
        (gpu, "device_adds"), (host + gpu, "peak"),
    )]
    errors = [max(float(r["max_abs"]) for r in batch) for batch in (host, gpu)]
    writer.writerow((*shape, budget >> 10, *(f"{t / 1e6:.6f}" for t in times),
                     f"{times[1] / times[2]:.6f}", *traffic,
                     *(f"{e:.9g}" for e in errors)))
