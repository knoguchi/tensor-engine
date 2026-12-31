"""Check equal placements and summarize graph, legacy and critical orders."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).parent / "history/critical-path/black.csv"
)
modes = ("graph", "legacy", "critical")
times = defaultdict(dict)
counters = {}
placements = {}
with path.open() as f:
    for row in csv.DictReader(f):
        gpu = row.pop("gpu_ids")
        order = row.pop("gpu_order")
        assert sorted(map(int, order.split("+"))) == list(map(int, gpu.split("+")))
        mode, graph = row.pop("mode"), row.pop("graph")
        r = {k: int(v) for k, v in row.items()}
        case = graph, r["rows"], r["k"], r["n"], r["budget"]
        key = case, mode
        trial, ns = r.pop("trial"), r.pop("ns")
        assert mode in modes and trial not in times[key] and ns > 0
        assert placements.setdefault(case, gpu) == gpu
        assert r["peak"] <= r["budget"] and r["chosen_ns"] <= r["base_ns"]
        assert (r["base_ns"] > 0) == (mode == "critical")
        assert counters.setdefault(key, (r, order)) == (r, order)
        times[key][trial] = ns

mib = 1 << 20
changes = []
changed = 0
assert len(placements) == 42
print("| Graph | Rows × K × N | Budget MiB | Graph / legacy / critical µs | Change | H2D MiB | D2H MiB | Evictions | Peak MiB |")
print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for case in placements:
    keys = [(case, m) for m in modes]
    assert all(set(times[k]) == set(range(21)) for k in keys)
    g, a, b = [median(times[k].values()) / 1000 for k in keys]
    delta = 100*(b/a - 1)
    changes.append(delta)
    graph, rows, k, n, budget = case
    stats = [counters[key][0] for key in keys]
    changed += stats[2]["chosen_ns"] < stats[2]["base_ns"]
    for metric in ("h2d", "d2h", "evictions", "spill", "reload"):
        assert stats[2][metric] <= stats[1][metric]
    fields = []
    for metric in ("h2d", "d2h", "evictions", "peak"):
        values = [s[metric] / (1 if metric == "evictions" else mib) for s in stats]
        fields.append(" / ".join(f"{x:g}" for x in (values[:1] if len(set(values)) == 1 else values)))
    print(f"| {graph} | {rows}×{k}×{n} | {budget/mib:g} | {g:.1f} / {a:.1f} / {b:.1f} | "
          f"{delta:+.2f}% | " + " | ".join(fields) + " |")
print(f"\nChanged orders: {changed}/42. Median time change: {median(changes):+.2f}%. "
      f"Range: {min(changes):+.2f}% to {max(changes):+.2f}%.")
