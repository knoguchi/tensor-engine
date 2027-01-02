"""Collapse P-core timings and check outputs across runs and execution policies."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("plans.csv")
def read(path):
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[field] for field in ("rows", "k", "n", "plan", "revision", "policy"))
            groups[key].append(row)
    return groups


groups = read(path)
control = read(path.with_name("fast-control.csv"))

def fingerprint(records):
    values = {row["fingerprint"] for row in records}
    if len(values) != 1:
        raise ValueError(f"outputs varied across trials: {values}")
    return values.pop()


out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow([
    "rows", "k", "n", "plan", "control_276_us", "control_277_us", "fast_us",
    "bounded_us", "deterministic_us", "max_abs", "max_rel", "same_fast_output",
])
for key in sorted(k for k in groups if k[-2:] == ("277", "fast")):
    shape = key[:-2]
    old = groups[(*shape, "276", "fast")]
    fast = groups[key]
    bounded = groups[(*shape, "277", "bounded")]
    deterministic = groups[(*shape, "277", "deterministic")]
    controls = [control[(*shape, revision, "fast")] for revision in ("276", "277")]
    assert all(len(g) == 14 for g in (old, fast, bounded, deterministic, *controls)), shape
    assert all(fingerprint(run) == fingerprint(fast) for run in (bounded, *controls)), shape
    assert fingerprint(deterministic) == fingerprint(groups[(*shape[:3], "cpu", "276", "fast")]), shape
    unchanged = fingerprint(old) == fingerprint(fast)
    out.writerow([
        *shape, *[f"{median(int(r['ns']) for r in g) / 1000:.3f}" for g in (*controls, fast, bounded, deterministic)],
        f"{max(float(r['abs_error']) for r in fast):.9g}",
        f"{max(float(r['rel_error']) for r in fast):.9g}", int(unchanged),
    ])
