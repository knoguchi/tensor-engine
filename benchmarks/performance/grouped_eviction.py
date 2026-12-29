"""Compare grouped CUDA graph eviction with the saved #71 sweep."""

import argparse
from pathlib import Path

from grouped import ROWS
from grouped_budget import BUDGETS, extract, report
from grouped_chain import DEPTHS

SKEW = (128, 512, 1024, 512, 2048, 512, 4096, 512)
HISTORY = Path(__file__).parent / "history"


def sequence(warm):
    return [(rows, depth, i) for depth in DEPTHS for i in range(6)
            for rows in (warm if i else ROWS)]


def compare(root, traces=None):
    for budget in BUDGETS:
        yield "#71", budget, 75, report(HISTORY / "grouped-pr71" / str(budget), budget)
        for mode, warm in (("uniform", ROWS), ("skew", SKEW)):
            path = Path(mode) / str(budget)
            order = sequence(warm)
            if traces:
                extract(traces / path / "cache.sqlite", root / path / "budget.csv", sequence=order)
            yield mode, budget, len(warm) * 5 * len(DEPTHS), report(
                root / path, budget, sequence=order)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HISTORY / "grouped-pr72")
    parser.add_argument("--traces", type=Path, help="Nsight SQLite root with uniform and skew subdirectories")
    args = parser.parse_args()
    print("| Case | Bytes | Hits | Graphs cold / warm | Init ms | 2 stages ms | 4 stages ms | 8 stages ms | Cache MiB | Live MiB | Reserved MiB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, budget, total, data in compare(args.directory, args.traces):
        init, cold, warm, hits, x, y, z, held, live, reserved, _ = data
        print(f"| {name} | {budget} | {hits}/{total} | {cold} / {warm} | {init:.3f} | "
              f"{x:.3f} | {y:.3f} | {z:.3f} | {held:.2f} | {live:.2f} | {reserved:g} |")
