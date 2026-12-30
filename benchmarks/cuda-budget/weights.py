"""Validate and compare --weights with an optional --weight-bytes recording, one row per paired case."""
import csv
import gzip
import sys
from collections import OrderedDict, defaultdict
from fractions import Fraction
from statistics import median

MIB = 2**20
groups = defaultdict(list)
if len(sys.argv) not in (2, 3):
    sys.exit("usage: weights.py weights.csv[.gz] [weight-bytes.csv[.gz]]")
compare = len(sys.argv) == 3
for index, path in enumerate(sys.argv[1:]):
    policies = ("WeightBytes",) if index else ("Lru", "WeightCost")
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as src:
        for row in csv.DictReader(src):
            assert row["policy"] in policies
            key = int(row["width"]), row["trace"], int(row["capacity_mib"]), row["policy"]
            groups[key].append(row)


# #81 host-to-device medians in ns, keyed by weight size in MiB.
UPLOAD = {1: 84829, 2: 147285, 4: 268782, 8: 549084}
traces = {"cycle": "012012012012", "hot": "220212202122"}


def replay(width, trace, capacity, policy):
    """Reconstruct weight uploads from the fixed graph, independent of wall time."""
    idle = OrderedDict()
    copies = []
    for model in map(int, traces[trace]):
        square = 4 * width * width // MIB
        other = 4 * width * (512 << model) // MIB
        slots = dict(enumerate((square, other, other)))
        cached = idle.pop(model, {})
        copies.extend(size for slot, size in slots.items() if slot not in cached)
        need = sum(slots.values()) + sum(sum(v.values()) for v in idle.values()) - capacity
        while need > 0:
            victim, old = idle.popitem(last=False)
            if policy == "Lru" or sum(old.values()) <= need:
                need -= sum(old.values())
                continue
            # Order once using the shortfall at the start of this partial trim.
            def rank(slot):
                size = old[slot]
                price = UPLOAD[size] if policy == "WeightCost" else size
                return Fraction(price, min(need, size)), -size, slot

            for slot in sorted(old, key=rank):
                need -= old.pop(slot)
                if need <= 0:
                    break
            if old:
                idle[victim] = old
                idle.move_to_end(victim, last=False)
        idle[model] = slots
    return copies


def summarize(width, trace, capacity, policy):
    samples = groups.pop((width, trace, capacity, policy))
    assert sorted(int(s["trial"]) for s in samples) == list(range(1, 12))
    budget = capacity * MIB + 32 * 4 * (width + 2048)
    weights = [4 * width * (width + 2 * h) for h in (512, 1024, 2048)]
    requested = sum(weights[int(i)] for i in traces[trace])
    copies = replay(width, trace, capacity, policy)
    io = 12 * 32 * 4 * width
    for field in ("matched_bytes", "peak_bytes", "uploads", "h2d_bytes"):
        assert len({s[field] for s in samples}) == 1
    for s in samples:
        assert 0 <= float(s["max_error"]) <= 1e-5
        assert int(s["elapsed_ns"]) > 0
        assert int(s["budget_bytes"]) == budget
        assert max(weights) <= int(s["peak_bytes"]) <= budget
        assert int(s["d2h_bytes"]) == io
        assert int(s["uploads"]) == 12 + len(copies)
        assert int(s["h2d_bytes"]) == io + MIB * sum(copies)
        assert int(s["h2d_bytes"]) + int(s["matched_bytes"]) == requested + io
        if capacity * MIB >= sum(weights):
            assert int(s["h2d_bytes"]) == sum(weights) + io
    return (median(int(s["elapsed_ns"]) for s in samples) / 1e6,
            int(samples[0]["h2d_bytes"]) / MIB, int(samples[0]["peak_bytes"]) / MIB,
            int(samples[0]["uploads"]), sum(UPLOAD[v] for v in copies) / 1e6)


if compare:
    print("| Width | Trace | MiB | Time ms | Granularity | Pricing | H2D MiB | Uploads | Peak MiB | Est. weight ms |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
else:
    print("| Width | Sequence | Weight MiB | Time ms | Time saved | H2D MiB | Peak MiB |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
for width, sizes in [(512, (9, 10, 12, 14, 16, 17)), (1024, (20, 24, 28, 32, 36, 40))]:
    for trace in ("cycle", "hot"):
        for capacity in sizes:
            a, b = [summarize(width, trace, capacity, p) for p in ("Lru", "WeightCost")]
            if compare:
                x = summarize(width, trace, capacity, "WeightBytes")
                print(f"| {width} | {trace} | {capacity} | {a[0]:.3f} / {x[0]:.3f} / {b[0]:.3f} "
                      f"| {1-x[0]/a[0]:+.1%} | {1-b[0]/x[0]:+.1%} "
                      f"| {a[1]} / {x[1]} / {b[1]} | {a[3]} / {x[3]} / {b[3]} "
                      f"| {a[2]} / {x[2]} / {b[2]} | {a[4]:.3f} / {x[4]:.3f} / {b[4]:.3f} |")
                continue
            print(f"| {width} | {trace} | {capacity} | {a[0]:.3f} / {b[0]:.3f} "
                  f"| {1-b[0]/a[0]:.1%} | {a[1]} / {b[1]} | {a[2]} / {b[2]} |")
assert not groups
