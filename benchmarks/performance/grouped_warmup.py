"""Compare grouped warmup reuse against the saved #72 cache sweep."""

import argparse
from pathlib import Path
from statistics import median

from grouped import ROWS
from grouped_budget import BUDGETS, extract, report
from grouped_cache import load
from grouped_chain import DEPTHS
from grouped_eviction import HISTORY, SKEW, sequence


def metrics(folder, budget, order):
    data = report(folder, budget, sequence=order)
    samples = load(folder / "cache.csv", sequence=order)
    prep = [median(sum(r[3] for r in samples if r[1:3] == (n, i))
                   for i in range(1, 6)) / 1e6 for n in DEPTHS]
    return data, prep


def compare(root, traces=None):
    for mode, warm in (("uniform", ROWS), ("skew", SKEW)):
        order = sequence(warm)
        for budget in BUDGETS:
            path = Path(mode) / str(budget)
            if traces:
                extract(traces / path / "cache.sqlite", root / path / "budget.csv",
                        sequence=order, reuse=True)
            old = metrics(HISTORY / "grouped-pr72" / path, budget, order)
            new = metrics(root / path, budget, order)
            yield mode, budget, old, new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HISTORY / "grouped-pr73")
    parser.add_argument("--traces", type=Path, help="parent of uniform and skew SQLite exports")
    args = parser.parse_args()
    print("| Sequence | Bytes | PR | Cold prep | 2 prep | 2 total | 4 prep | 4 total | 8 prep | 8 total | Cache MiB | Live MiB | Reserved MiB |")
    print("| --- | ---: | --- |" + " ---: |" * 10)
    for mode, budget, old, new in compare(args.directory, args.traces):
        for pr, (data, prep) in ((72, old), (73, new)):
            times = " | ".join(f"{p:.3f} | {t:.3f}" for p, t in zip(prep, data[4:7], strict=True))
            print(f"| {mode} | {budget} | #{pr} | {data[0]:.3f} | {times} | "
                  f"{data[7]:.2f} | {data[8]:.2f} | {data[9]:g} |")
