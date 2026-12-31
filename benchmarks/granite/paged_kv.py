"""Summarize synchronized phases from the paged_kv CUDA example."""

import csv
import sys
from collections import defaultdict
from statistics import median


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = int(row["queries"]), int(row["prompt"]), row["paged"], int(row["trial"])
        if int(row["mismatches"]):
            raise ValueError(f"prediction mismatch in {key}")
        groups[key].append({k: int(v) for k, v in row.items() if k != "paged"})

    cases = defaultdict(list)
    for (n, p, mode, trial), workers in sorted(groups.items()):
        if sorted(w["worker"] for w in workers) != list(range(n)):
            raise ValueError(f"incomplete trial {n}, {p}, {mode}, {trial}")
        pre = max(w["prefill_end_ns"] for w in workers) - min(w["start_ns"] for w in workers)
        dec = max(w["end_ns"] for w in workers) - min(w["decode_start_ns"] for w in workers)
        peak = sum(w["peak_bytes"] for w in workers) / 2**20
        kv = sum(w["kv_bytes"] for w in workers) / 2**20
        cases[n, p, mode].append((n * p * 1e9 / pre, n * 128 * 1e9 / dec, peak, kv))

    for n, p in sorted({(n, p) for n, p, _ in cases}):
        pair = []
        for mode in ["false", "true"]:
            runs = cases[n, p, mode]
            if not runs and (n, p, mode) == (4, 4096, "false"):
                pair.append(None)
                continue
            if len(runs) != 3:
                raise ValueError(f"expected three trials for {n}, {p}, {mode}")
            pre, dec, peak, kv = zip(*runs)
            pair.append((median(pre), median(dec), max(peak), max(kv)))
        yield n, p, *pair


if __name__ == "__main__":
    for n, p, baseline, paged in summarize(csv.DictReader(sys.stdin)):
        if baseline is None:
            print(f"| {n} | {p} | " + " | ".join(f"— → {y:.1f}" for y in paged) + " |")
            continue
        cols = [f"{x:.1f} → {y:.1f} ({100 * (y/x-1):+.1f}%)" for x, y in zip(baseline, paged)]
        print(f"| {n} | {p} | " + " | ".join(cols) + " |")
