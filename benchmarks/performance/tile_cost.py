"""Compare calibrated tiling to the stored #122 GPU runs."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

history = Path(__file__).parent / "history"


def collect(folder):
    runs = defaultdict(list)
    metrics = {}
    for i in (1, 2, 3):
        path = folder / f"tiles{i}.csv"
        trials = defaultdict(dict)
        with (path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
            for row in csv.DictReader(f):
                if row["tiled"] != "1":
                    continue
                key = tuple(int(row[k]) for k in ("k", "n", "m", "budget"))
                k, n, m, budget = key
                trial = int(row["trial"])
                assert trial not in trials[key] and float(row["error"]) == 0
                trials[key][trial] = int(row["ns"])
                values = tuple(int(row[k]) for k in ("peak", "h2d", "d2h"))
                assert metrics.setdefault(key, values) == values
                peak, up, down = values
                assert 0 < peak <= budget and up >= 4*(m*k+k*n) and down == 4*m*n
        for key, samples in trials.items():
            assert set(samples) == set(range(2, 11)) and min(samples.values()) > 0
            runs[key].append(median(samples.values()))
    assert len(runs) == 18 and all(len(times) == 3 for times in runs.values())
    return {key: (median(times)/1e6, metrics[key]) for key, times in runs.items()}


if __name__ == "__main__":
    old = collect(history / "tiled-matmul")
    new = collect(Path(sys.argv[1]) if len(sys.argv) > 1 else history / "tile-cost")
    print("| K×N | Rows | Budget MiB | Time ms | Saved | H2D MiB | D2H MiB | Peak MiB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in sorted(old):
        k, n, m, budget = key
        before, a = old[key]
        after, b = new[key]
        def pair(i):
            return " / ".join(f"{x / 2**20:.4f}".rstrip("0").rstrip(".")
                              for x in dict.fromkeys((a[i], b[i])))
        print(f"| {k}×{n} | {m} | {budget/2**20:g} | {before:.3f} / {after:.3f} | "
              f"{100*(1-after/before):.2f}% | {pair(1)} | {pair(2)} | {pair(0)} |")
