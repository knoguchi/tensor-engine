"""Validate and compare the two --weights policies, one row per paired case."""
import csv
import gzip
import sys
from collections import defaultdict
from statistics import median

MIB = 2**20
groups = defaultdict(list)
path = sys.argv[1]
with (gzip.open if path.endswith(".gz") else open)(path, "rt") as src:
    for row in csv.DictReader(src):
        key = int(row["width"]), row["trace"], int(row["capacity_mib"]), row["policy"]
        groups[key].append(row)


def summarize(width, trace, capacity, policy):
    samples = groups.pop((width, trace, capacity, policy))
    assert sorted(int(s["trial"]) for s in samples) == list(range(1, 12))
    budget = capacity * MIB + 32 * 4 * (width + 2048)
    weights = [4 * width * (width + 2 * h) for h in (512, 1024, 2048)]
    uses = (4, 4, 4) if trace == "cycle" else (2, 2, 8)
    requested = sum(w * n for w, n in zip(weights, uses))
    io = 12 * 32 * 4 * width
    for field in ("matched_bytes", "peak_bytes", "uploads", "h2d_bytes"):
        assert len({s[field] for s in samples}) == 1
    for s in samples:
        assert 0 <= float(s["max_error"]) <= 1e-5
        assert int(s["elapsed_ns"]) > 0
        assert int(s["budget_bytes"]) == budget
        assert max(weights) <= int(s["peak_bytes"]) <= budget
        assert int(s["d2h_bytes"]) == io
        assert 21 <= int(s["uploads"]) <= 48
        assert int(s["h2d_bytes"]) + int(s["matched_bytes"]) == requested + io
        if capacity * MIB >= sum(weights):
            assert int(s["h2d_bytes"]) == sum(weights) + io
    return (median(int(s["elapsed_ns"]) for s in samples) / 1e6,
            int(samples[0]["h2d_bytes"]) / MIB, int(samples[0]["peak_bytes"]) / MIB)


print("| Width | Sequence | Weight MiB | Time ms | Time saved | H2D MiB | Peak MiB |")
print("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
for width, sizes in [(512, (9, 10, 12, 14, 16, 17)), (1024, (20, 24, 28, 32, 36, 40))]:
    for trace in ("cycle", "hot"):
        for capacity in sizes:
            a, b = [summarize(width, trace, capacity, p) for p in ("Lru", "WeightCost")]
            print(f"| {width} | {trace} | {capacity} | {a[0]:.3f} / {b[0]:.3f} "
                  f"| {1-b[0]/a[0]:.1%} | {a[1]} / {b[1]} | {a[2]} / {b[2]} |")
assert not groups
