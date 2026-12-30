"""Combine #81, #122 and #127 measurements for tiled product sharing."""
from pathlib import Path
import csv
import gzip
import sys
from collections import defaultdict
from statistics import median
from placement import calibration
from tile_cost import collect, history

for line in calibration():
    print(*line)
folder = Path(sys.argv[1])
worker = int((folder / "worker.txt").read_text())
blocks = defaultdict(list)
with (folder / "worker.csv").open() as f:
    for row in csv.DictReader(f):
        blocks[row["m"], row["k"], row["n"]].append(int(row["ns"]))
for key, times in blocks.items():
    assert len(times)==17
    print("worker", *key, sorted(times)[12])
gpu = collect(history / "tile-pipeline")
cpu = defaultdict(list)
for i in (1, 2, 3):
    samples = defaultdict(list)
    with gzip.open(history / "tiled-matmul" / f"tiles{i}.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["tiled"] == "0" and row["peak"] == "0":
                key = tuple(int(row[k]) for k in ("k", "n", "m", "budget"))
                samples[key].append(int(row["ns"]))
    for key, trial in samples.items():
        assert len(trial) == 9
        cpu[key].append(median(trial))
assert len(cpu) == 12
for key, times in sorted(cpu.items()):
    k, n, m, budget = key
    print("share", m, k, n, budget, median(times), round(gpu[key][0] * 1e6), worker)

joined = defaultdict(list)
for path in sorted(folder.glob("probe*.csv")):
    with path.open() as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in ("m","k","n","budget","cpu_rows"))
            assert float(r["error"]) == 0 and key[-1] > 0
            joined[key].append(int(r["ns"]))
for key, times in joined.items():
    assert len(times)==9
    print("joined", *key, *times)
