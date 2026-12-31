"""Verify and summarize the serial and overlapping row-tile trials."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).parent / "history/branch-tiles/black.csv"
)
samples = defaultdict(dict)
counters = {}
mib = 1 << 20
with path.open() as f:
    for row in csv.DictReader(f):
        mode = row.pop("mode")
        r = {k: int(v) for k, v in row.items()}
        key = r["budget"], mode
        trial = r.pop("trial")
        time, shared = r.pop("ns"), r.pop("concurrent_ns")
        assert trial not in samples[key] and 0 <= shared <= time
        assert r["peak"] <= r["budget"]
        assert r["h2d"] == 16385 * 512 * 4 + mib and r["reload"] == 0
        assert r["d2h"] == 2 * 16385 * 512 * 4
        assert r["spill"] <= r["d2h"]
        assert r["consumer_tiles"] in (0, r["tiles"])
        assert r["consumer_tiles"] or not shared
        assert counters.setdefault(key, r) == r
        samples[key][trial] = time, shared

assert len(samples) == 14
print("| MiB | Tiles | Median ms | Time change | Concurrent ms | Evictions | Spill MiB | Peak MiB |")
print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for budget in (2, 4, 8, 16, 32, 64, 128):
    keys = [(budget * mib, mode) for mode in ("serial", "overlap")]
    assert all(set(samples[k]) == set(range(11)) for k in keys)
    a, b = [median(v[0] for v in samples[k].values()) / 1e6 for k in keys]
    shared = median(v[1] for v in samples[keys[1]].values()) / 1e6
    x, y = [counters[k] for k in keys]
    assert not x["consumer_tiles"] and not x["evictions"]
    assert bool(shared) == bool(y["consumer_tiles"])
    print(f"| {budget} | {x['tiles']} / {y['tiles']} | {a:.3f} / {b:.3f} | "
          f"{100*(b/a-1):+.2f}% | {shared:.3f} | 0 / {y['evictions']} | "
          f"0 / {y['spill']/mib:g} | {x['peak']/mib:g} / {y['peak']/mib:g} |")
