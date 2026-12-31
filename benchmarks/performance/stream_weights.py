"""Verify paired M/N and K tiling samples and print medians in ms and MiB."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

MIB = 1 << 20


def report(path, trials):
    groups = defaultdict(dict)
    with path.open() as data:
        for raw in csv.DictReader(data):
            r = {key: int(value) for key, value in raw.items()}
            key = tuple(r[name] for name in ("m", "k", "n", "budget"))
            m, k, n, budget = key
            assert r["error"] == 0 and 0 < r["peak"] <= budget
            assert r["d2h"] == 4 * m * n and r["h2d"] >= 4 * (m + n) * k
            pair = (r["trial"], r["mode"])
            assert pair not in groups[key]
            groups[key][pair] = r
    assert len(groups) == (2 if trials == 2 else 6)
    for (m, k, n, budget), pairs in groups.items():
        assert set(pairs) == {(i, j) for i in range(trials) for j in range(2)}
        times, peaks = [], []
        for mode in (0, 1):
            runs = [pairs[i, mode] for i in range(int(trials > 2), trials)]
            times.append(median(r["ns"] for r in runs) / 1e6)
            peaks.append(max(r["peak"] for r in runs) / MIB)
        up, down = 4 * (m + n) * k, 4 * m * n
        assert all((r["h2d"], r["d2h"]) == (up, down) for r in pairs.values())
        print(f"| {m} × {k} × {n} | {budget // MIB} | {times[0]:.3f} | "
              f"{times[1]:.3f} | {100 * (times[1] / times[0] - 1):+.2f}% | "
              f"{up / MIB:.3f} / {down / MIB:.3f} | {peaks[0]:.3f} / {peaks[1]:.3f} |")


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "history/stream-weights"
    print("| M × K × N | Budget | M/N ms | K ms | Time change | H2D / D2H | Peak M/N / K |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    report(root / "small.csv", 7)
    report(root / "large.csv", 2)
