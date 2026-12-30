"""Validate and summarize the budget example's --models CSV."""
import csv
import gzip
import math
import sys
from collections import defaultdict
from statistics import median

W = 4 * 1024**2
groups = defaultdict(list)
path = sys.argv[1]
with (gzip.open if path.endswith(".gz") else open)(path, "rt") as source:
    for row in csv.DictReader(source):
        key = int(row["rows"]), row["trace"], int(row["slots"]), row["policy"]
        groups[key].append(row)

print("rows trace slots policy hits evictions H2D_MiB peak_MiB blocked_ms total_ms")
for (rows, trace, slots, policy), samples in sorted(groups.items()):
    assert rows in (1, 64, 256) and trace in ("cycle", "hot", "shift")
    assert slots in range(5) and (policy == "Lru" or (slots and policy == "SecondChance"))
    assert sorted(int(s["trial"]) for s in samples) == list(range(1, 12))
    tensor = rows * 4096
    budget = slots * W + 2 * tensor if slots else 0
    hits = int(samples[0]["hits"])
    assert 0 <= hits <= (8 if slots else 0)
    up = 12 * tensor + (12 - hits) * W if slots else 0
    evictions = 12 - hits - slots if slots else 0
    expected = dict(budget_bytes=budget, peak_bytes=budget, cached_bytes=slots * W,
                    hits=hits, evictions=evictions, uploads=24 - hits if slots else 0,
                    downloads=12 if slots else 0, h2d_bytes=up,
                    d2h_bytes=12 * tensor if slots else 0)
    for s in samples:
        for field, value in expected.items():
            assert int(s[field]) == value, (s, field, value)
        assert math.isfinite(float(s["max_error"])) and 0 <= float(s["max_error"]) <= 1e-5
        assert 0 <= int(s["blocked_ns"]) <= int(s["elapsed_ns"])
    times = [median(int(s[f]) for s in samples) / 1e6 for f in ("blocked_ns", "elapsed_ns")]
    print(rows, trace, slots, policy, hits, evictions, up / 2**20, budget / 2**20,
          *(f"{ms:.3f}" for ms in times))
assert len(groups) == 81
