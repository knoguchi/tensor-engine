"""Group the per-node profile by placement, phase and operation."""

import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path


def aggregate(rows):
    totals = defaultdict(lambda: [0, 0, 0, 0])
    for row in rows:
        key = (int(row["budget_bytes"]), row["phase"], row["device"], row["op"])
        for i, field in enumerate(("calls", "elapsed_ns", "h2d_bytes", "d2h_bytes")):
            totals[key][i] += int(row[field])
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    reader = gzip.open if args.profile.suffix == ".gz" else open
    with reader(args.profile, "rt") as stream:
        totals = aggregate(csv.DictReader(stream))
    if not totals:
        parser.error("empty profile")
    phases = defaultdict(int)
    for (budget, phase, _, _), (_, ns, _, _) in totals.items():
        phases[budget, phase] += ns
    print("| MiB | Phase | Device | Operation | Calls | Total ms | Share | H→D bytes | D→H bytes |")
    print("|---:|---|---|---|---:|---:|---:|---:|---:|")
    for key in sorted(totals, key=lambda k: (k[0], k[1], -totals[k][1])):
        budget, phase, device, op = key
        count, ns, up, down = totals[key]
        share = ns / max(1, phases[budget, phase])
        print(f"| {budget / 2**20:g} | {phase} | {device} | {op} | {count} | {ns/1e6:.3f} "
              f"| {share:.1%} | {up} | {down} |")


if __name__ == "__main__":
    main()
