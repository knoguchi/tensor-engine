"""Compare shared admission with the archived #133 independent sessions."""
import math
import sys
from collections import defaultdict
from statistics import median
from pathlib import Path

from mixed_matmul import history, read, results


def p95(samples):
    return sorted(samples)[math.ceil(.95 * len(samples)) - 1]


def collect(folder, mode):
    metrics = results(folder, mode)
    tails = defaultdict(list)
    waits = defaultdict(list)
    reservations = defaultdict(int)
    for run in range(1, 5):
        for key, calls in read(folder, mode + str(run), 11).items():
            budgets = {r["session"]: r["budget"] for r in calls}
            total = sum(budgets.values())
            cap = max(total // 2, max(budgets.values())) if mode == "limited" else total
            for r in calls:
                if mode != "mixed":
                    assert r["capacity"] == cap
                    assert r["peak"] <= r["budget"] <= r["reserved"] <= cap
                    assert r["wait_ns"] <= r["end"] - r["start"]
                    reservations[key] = max(reservations[key], r["reserved"])
                if r["trial"] >= 2:
                    tails[key, r["session"] % 2].append((r["end"] - r["start"]) / 1e6)
                    waits[key].append(r.get("wait_ns", 0) / 1e6)
    return {key: (v[0], p95(tails[key, 0]), p95(tails[key, 1]), v[5], v[6],
                  v[8], reservations[key] / 2**20, p95(waits[key])) for key, v in metrics.items()}


def main():
    old = collect(history / "mixed-matmul/evaluation", "mixed")
    folder = history / "shared-budget" if len(sys.argv) == 1 else Path(sys.argv[1]).resolve()
    new = [collect(folder, name) for name in ("full", "limited")]
    print("| Clients | Pair | Room | Calls/s | A p95 ms | B p95 ms | DMA MiB | Call peak MiB | Active % | Reserved peak MiB | Wait p95 ms |")
    print("| ---: | ---: | --- |" + " ---: |" * 8)
    for key in sorted(old):
        width, pair, room = key
        cols = list(zip(old[key], *(run[key] for run in new)))
        cells = [" / ".join(f"{x:.2f}" for x in col[int(i >= 6):])
                 for i, col in enumerate(cols)]
        print(f"| {width} | {pair+1} | {['Low','High'][room]} | " + " | ".join(cells) + " |")
    print()
    print("| Pool | Clients | Calls/s Δ | A p95 Δ | B p95 Δ | DMA Δ | Call peak Δ | Active Δ (pp) |")
    print("| --- | --- |" + " ---: |" * 6)
    for name, run in zip(("Full", "Limited"), new):
        for width in (2, 4, 8, None):
            keys = [k for k in old if width is None or k[0] == width]
            changes = [median((run[k][i] - old[k][i]) *
                              (1 if i == 5 else 100 / old[k][i]) for k in keys)
                       for i in range(6)]
            print(f"| {name} | {width or 'All'} | " +
                  " | ".join(f"{x:+.2f}" + ("%" if i < 5 else "")
                             for i, x in enumerate(changes)) + " |")


if __name__ == "__main__":
    main()
