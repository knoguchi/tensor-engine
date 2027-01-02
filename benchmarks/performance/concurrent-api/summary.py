"""Reduce request, acquisition and NVML samples without pairing independent logs."""

import csv
import math
import sys
from pathlib import Path
from statistics import mean


def read(path):
    with path.open() as f:
        rows = csv.reader(f)
        next(rows)
        return [tuple(map(int, r)) for r in rows]


def percentile(data, p):
    return sorted(data)[math.ceil(len(data) * p) - 1]


def summarize(folder, level, rows=1024):
    requests = read(folder / "requests.csv")
    locks = read(folder / "locks.csv")
    samples = read(folder / "gpu.csv")
    elapsed = max(b for _, _, b in requests)
    latency = [b - a for _, a, b in requests]
    waits = [w for _, w, _ in locks]
    held = [h for _, _, h in locks]
    if (
        len(requests) != len(locks)
        or any(n != rows for n, _, _ in locks)
        or {i for i, _, _ in requests} != set(range(level))
    ):
        raise ValueError(folder)
    busy = [u for t, u, _, _ in samples if t >= 10**9]
    return [
        len(requests),
        len(requests) * 1e9 / elapsed,
        mean(latency) / 1e6,
        *[percentile(latency, p) / 1e6 for p in (0.5, 0.95, 0.99)],
        mean(waits) / 1e6,
        percentile(waits, 0.95) / 1e6,
        mean(held) / 1e6,
        100 * sum(waits) / sum(latency),
        100 * sum(held) / elapsed,
        mean(busy),
        *[max(row[i] for row in samples) / 2**20 for i in (2, 3)],
    ]


if __name__ == "__main__":
    modes = ("ch",) if len(sys.argv) > 2 else ("c", "ch")
    levels = tuple(map(int, sys.argv[2:])) or (1, 2, 4, 8, 16, 32)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "path",
            "clients",
            "calls",
            "qps",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "wait_ms",
            "wait_p95_ms",
            "held_ms",
            "wait_pct",
            "lock_busy_pct",
            "gpu_pct",
            "vram_mib",
            "rss_mib",
        ]
    )
    for mode in modes:
        for n in levels:
            values = summarize(Path(sys.argv[1]) / mode / str(n), n)
            out.writerow([mode, n, *[round(v, 6) for v in values]])
