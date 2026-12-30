"""Check paired tiling measurements and regenerate the results table."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "history/tiled-matmul"
times = defaultdict(list)
metrics = {}
for run in range(1, 4):
    samples = defaultdict(dict)
    path = root / f"tiles{run}.csv"
    with (path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) for k in ("k", "n", "m", "budget", "tiled"))
            k, n, m, budget, tiled = key
            trial = int(row["trial"])
            assert trial not in samples[key] and float(row["error"]) == 0
            samples[key][trial] = int(row["ns"])
            values = tuple(int(row[k]) for k in ("peak", "h2d", "d2h"))
            assert metrics.setdefault(key, values) == values
            peak, up, down = values
            if tiled or budget == 4 * (m*k + k*n + m*n):
                assert 0 < peak <= budget and up >= 4 * (m*k + k*n) and down == 4*m*n
            else:
                assert not any(values)
    assert len(samples) == 36
    for key, trials in samples.items():
        assert set(trials) == set(range(2, 11))
        times[key].append(median(trials.values()))

print("| K×N | Rows | Budget MiB | Off / on ms | Speedup | Peak MiB | H2D MiB | D2H MiB |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for k, n, m, budget, tiled in sorted(times):
    if not tiled:
        continue
    key = (k, n, m, budget)
    off, on = (median(times[key + (mode,)]) / 1e6 for mode in (0, 1))
    counters = " | ".join(f"{v / 2**20:.4f}" for v in metrics[key + (1,)])
    print(f"| {k}×{n} | {m} | {budget / 2**20:g} | {off:.3f} / {on:.3f} | {off/on:.3f}× | {counters} |")
