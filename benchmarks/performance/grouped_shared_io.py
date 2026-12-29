"""Compare shared grouped graph buffers with the saved #73 sweep."""

import argparse
from pathlib import Path
from statistics import median

from grouped import ROWS
from grouped_budget import BUDGETS, extract, report
from grouped_cache import load
from grouped_chain import DEPTHS
from grouped_eviction import HISTORY, SKEW, sequence

MINIMUM = 189174784


def compare(root, traces=None):
    for mode, warm in (("uniform", ROWS), ("skew", SKEW)):
        order = sequence(warm)
        for budget in (MINIMUM, *BUDGETS):
            path = Path(mode) / str(budget)
            folder = root / path
            if traces:
                extract(traces / path / "cache.sqlite", folder / "budget.csv",
                        sequence=order, reuse=True)
            old = None if budget == MINIMUM else report(
                HISTORY / "grouped-pr73" / path, budget, sequence=order)
            new = report(folder, budget, sequence=order)
            trace = load(folder / "budget.csv", sequence=order)
            fresh = load(folder / "refresh.csv", sequence=order)
            for (_, _, i, graphs, *_), sample in zip(trace, fresh, strict=True):
                if graphs != int(i == 0) or sample[-1] != new[-1]:
                    raise ValueError("unexpected graph creation or storage change")
            cycles = [median(sum(r[3] + r[4] for r in fresh if r[1:3] == (n, i))
                             for i in range(1, 6)) / 1e6 for n in DEPTHS]
            yield mode, budget, len(warm) * 5 * len(DEPTHS), old, new, cycles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HISTORY / "grouped-pr74")
    parser.add_argument("--traces", type=Path, help="parent of uniform and skew SQLite exports")
    args = parser.parse_args()
    print("| Sequence | Budget B | PR | Hits | Graphs cold / warm | 2 ms | 4 ms | 8 ms | 8 refresh ms | Cache MiB | Live MiB | Pool MiB |")
    print("| --- | ---: | --- |" + " ---: |" * 9)
    for mode, budget, total, old, new, cycles in compare(args.directory, args.traces):
        for pr, data in ((73, old), (74, new)):
            if data is None:
                continue
            _, c, w, h, x, y, z, held, live, pool, _ = data
            fresh = f"{cycles[-1]:.3f}" if pr == 74 else "—"
            print(f"| {mode} | {budget} | #{pr} | {h}/{total} | {c} / {w} | "
                  f"{x:.3f} | {y:.3f} | {z:.3f} | {fresh} | {held:.2f} | {live:.2f} | {pool:g} |")
