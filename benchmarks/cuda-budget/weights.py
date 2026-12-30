"""Compare pricing sweeps or frequency eviction against saved byte pricing."""
import csv
import gzip
import sys
from collections import OrderedDict, defaultdict
from fractions import Fraction
from statistics import median

MIB = 2**20
groups = defaultdict(list)
frequency = sys.argv[1:2] == ["--frequency"]
paths = sys.argv[2:] if frequency else sys.argv[1:]
if len(paths) not in ((2,) if frequency else (1, 2)):
    sys.exit("usage: weights.py weights.csv[.gz] [weight-bytes.csv[.gz]]"
             " or weights.py --frequency weight-bytes.csv.gz weight-frequency.csv.gz")
compare = not frequency and len(paths) == 2
original = {"cycle": "012012012012", "hot": "220212202122"}
traces = dict(original)
if frequency:
    traces.update(burst="001200120012", shift="001200112011")
for index, path in enumerate(paths):
    policies = ("WeightBytes",) if index else ("Lru", "WeightCost")
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as src:
        for row in csv.DictReader(src):
            if frequency:
                saved = row["trace"] in original and row["policy"] == "WeightBytes"
                assert saved == (index == 0)
            else:
                assert row["policy"] in policies
            key = int(row["width"]), row["trace"], int(row["capacity_mib"]), row["policy"]
            groups[key].append(row)


# #81 host-to-device medians in ns, keyed by weight size in MiB.
UPLOAD = {1: 84829, 2: 147285, 4: 268782, 8: 549084}



def replay(width, trace, capacity, policy):
    """Reconstruct weight uploads from the fixed graph, independent of wall time."""
    idle = OrderedDict()
    copies = []
    history = {}
    for step, model in enumerate(map(int, traces[trace])):
        square = 4 * width * width // MIB
        other = 4 * width * (512 << model) // MIB
        slots = dict(enumerate((square, other, other)))
        cached = idle.pop(model, {})
        copies.extend(size for slot, size in slots.items() if slot not in cached)
        need = sum(slots.values()) + sum(sum(v.values()) for v in idle.values()) - capacity
        if policy == "WeightFrequency" and need > 0:
            # Independently replay the last four retained calls per slot.
            for count in range(5):
                for victim, old in list(idle.items()):
                    candidates = [s for s in old if sum(t >= step - 4 for t in history[victim, s]) == count]
                    for slot in sorted(candidates, key=lambda s: (max(0, old[s]-need), -old[s], s)):
                        need -= old.pop(slot)
                        if need <= 0:
                            break
                    if not old:
                        del idle[victim]
                    if need <= 0:
                        break
                if need <= 0:
                    break
            assert need <= 0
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
        for slot in slots:
            history[model, slot] = (history[model, slot] if slot in cached else []) + [step]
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
    label = "Observed time change (positive is faster)" if frequency else "Time saved"
    print(f"| Width | Sequence | Weight MiB | Time ms | {label} | H2D MiB | Peak MiB |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
for width, sizes in [(512, (9, 10, 12, 14, 16, 17)), (1024, (20, 24, 28, 32, 36, 40))]:
    for trace in traces:
        for capacity in sizes:
            pair = ("WeightBytes", "WeightFrequency") if frequency else ("Lru", "WeightCost")
            a, b = [summarize(width, trace, capacity, p) for p in pair]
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
