"""Check the paired host upload trials and print their median times."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).parent / "history/input-prefetch/black.csv"
)
times = defaultdict(dict)
counts = {}
early = {}
mib = 1 << 20
with path.open() as f:
    for row in csv.DictReader(f):
        mode = row.pop("mode")
        r = {k: int(v) for k, v in row.items()}
        case = r["n"], r["budget"]
        key = case, mode
        trial = r.pop("trial")
        ns = r.pop("ns")
        prefetch = r.pop("prefetch")
        assert trial not in times[key] and ns > 0
        assert 0 <= prefetch <= min(4 * r["n"]**2 * 4, r["h2d"])
        assert mode == "prefetch" or prefetch == 0
        assert r["peak"] <= r["budget"]
        assert counts.setdefault(case, r) == r
        assert early.setdefault(key, prefetch) == prefetch
        times[key][trial] = ns

assert len(times) == 20 and len(counts) == 10
print("| N | Budget MiB | Demand ms | Prefetch ms | Time change | H2D / D2H MiB | Early MiB | Evictions | Peak MiB |")
print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for case, r in sorted(counts.items()):
    keys = [(case, mode) for mode in ("demand", "prefetch")]
    assert all(set(times[k]) == set(range(21)) for k in keys)
    a, b = [median(times[k].values()) / 1e6 for k in keys]
    print(f"| {case[0]} | {case[1]/mib:g} | {a:.3f} | {b:.3f} | {100*(b/a-1):+.2f}% | "
          f"{r['h2d']/mib:g} / {r['d2h']/mib:g} | {early[keys[1]]/mib:g} | "
          f"{r['evictions']} | {r['peak']/mib:g} |")
