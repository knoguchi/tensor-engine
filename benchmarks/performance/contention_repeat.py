"""Check the original 20 MiB regression under balanced execution orders."""
import math
import sys
from pathlib import Path
from statistics import mean, median

from concurrent_matmul import history, read

case = (2, 2048, 2048, 1024, 20*2**20)


def compare(folder, runs, modes, focus=False):
    rates = {}
    for mode in modes:
        rates[mode] = []
        times, rows = [], []
        for trial in range(1, runs+1):
            batch = read(folder, f"{mode}{trial}", 1 if focus else 32)[case]
            calls = [r for r in batch if r["trial"] >= 2]
            assert len(calls) == 18
            ns = max(r["end"] for r in calls) - min(r["start"] for r in calls)
            rates[mode].append(18e9/ns)
            times.extend((r["end"]-r["start"])/1e6 for r in calls)
            rows.extend(r["cpu"] for r in calls)
        print(mode, "calls/s, p50 ms, p95 ms, CPU %", median(rates[mode]), median(times),
              sorted(times)[math.ceil(.95*len(times))-1], mean(rows)*100/2048)
    base = rates[modes[0]]
    for mode in modes[1:]:
        changes = sorted(100*(x/y-1) for x, y in zip(rates[mode], base))
        print(mode, "ratio of medians %", 100*(median(rates[mode])/median(base)-1),
              "paired median %", median(changes), "wins", sum(x>0 for x in changes), "/", runs)
        if runs == 24:
            print("losses >=14.45%", sum(x <= -14.45 for x in changes))
            # Distribution-free interval for the median using order statistics.
            print("paired median 97.73% interval", changes[6], changes[-7])


if __name__ == "__main__":
    original = history / "matmul-contention"
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else original / "repeat"
    compare(original, 3, ["base", "final"])
    compare(folder, 4, ["base", "pilot"])
    compare(folder, 4, ["control", "final"])
    compare(folder / "focus", 24, ["base", "pilot", "final"], True)
