"""Summarize independent client, mutex and GPU sample streams."""

import argparse
import csv
import gzip
import math
from pathlib import Path
from statistics import mean

LEVELS = (1, 2, 4, 8, 16, 32)
HISTORY = Path(__file__).resolve().parent.parent / "history/clickhouse-pr80"


def read(folder, name):
    path = folder / (name + ".csv")
    with (path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
        return [tuple(map(int, row)) for row in list(csv.reader(f))[1:]]


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p / 100) - 1]


def summary(folder, level):
    requests = read(folder, "requests")
    locks = read(folder, "locks")
    gpu = read(folder, "gpu")
    if len(requests) != len(locks) or any(r != 1024 or w < 0 or h <= 0 for r, w, h in locks):
        raise ValueError("expected one GPU graph per request")
    if {worker for worker, _, _ in requests} != set(range(level)):
        raise ValueError("missing client")
    # Count overlapping requests independently of how long a query waits
    # inside the server. End events sort before starts at the same instant.
    events = [(a, 1) for _, a, _ in requests] + [(b, -1) for _, _, b in requests]
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    if peak != level:
        raise ValueError("target concurrency was not reached")
    duration = max(b for _, _, b in requests)
    if any(not 0 <= a < b for _, a, b in requests):
        raise ValueError("invalid client timestamps")
    if not gpu or any(not (0 <= t <= duration and 0 <= v <= 100) for t, v in gpu):
        raise ValueError("invalid GPU sample")
    latency = [(b-a)/1e6 for _, a, b in requests]
    waits = [w/1e6 for _, w, _ in locks]
    held = [h/1e6 for _, _, h in locks]
    if sum(held)*1e6 > duration or sum(waits)+sum(held) > sum(latency):
        raise ValueError("invalid critical section timing")
    return (len(requests), len(requests)*1e9/duration, mean(latency),
            percentile(latency,50), percentile(latency,95), percentile(latency,99),
            mean(waits), percentile(waits,95), mean(held), sum(waits)/sum(latency)*100,
            sum(held)*1e8/duration, mean(v for t, v in gpu if t >= 1_000_000_000))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=HISTORY)
    root = p.parse_args().directory
    print("| Clients | Queries | QPS | Mean ms | p50 | p95 | p99 | Wait ms | Wait p95 | Held ms | Wait share | Lock busy | GPU |")
    print("|" + " ---: |"*13)
    for n in LEVELS:
        count, qps, avg, p50, p95, p99, wait, w95, held, share, busy, gpu = summary(root / str(n), n)
        print(f"| {n} | {count} | {qps:.1f} | {avg:.2f} | {p50:.2f} | {p95:.2f} | {p99:.2f} | "
              f"{wait:.6f} | {w95:.6f} | {held:.2f} | {share:.1f}% | {busy:.1f}% | {gpu:.1f}% |")
