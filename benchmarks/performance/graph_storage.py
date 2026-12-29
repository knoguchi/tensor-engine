"""Compare shared storage planning against saved PR #77 replay runs."""

import argparse
from pathlib import Path

from graph_pipeline import HISTORY, LIMITS, ROWS, SKEW, extract, summarize


def compare(root=HISTORY / "graph-pr78/reuse", traces=None, baseline=HISTORY / "graph-pr77/reuse"):
    for name, visits in (("uniform", ROWS), ("skew", SKEW)):
        for budget in LIMITS:
            path = Path(name) / str(budget)
            folder = root / path
            if traces:
                extract(traces / path / "pipeline.sqlite", folder / "pipeline-trace.csv",
                        "pipeline", visits)
            expected = [f"checked {r},{i},{j},0" for i in range(6)
                        for j, r in enumerate(visits)]
            if (folder / "verify.log").read_text().splitlines() != expected:
                raise ValueError(f"unexpected correctness result in {folder}")
            old = summarize(baseline / path, "pipeline", budget, visits)
            new = summarize(folder, "pipeline", budget, visits)
            yield name, budget, old, new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HISTORY / "graph-pr78/reuse")
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    print("| Order | Budget B | #77 ms | #78 ms | Change | First ms | Graphs | Live MiB | Pool MiB | Pinned MiB |")
    print("| --- |" + " ---: |" * 9)
    for order, budget, old, new in compare(args.directory, args.traces):
        warm, first, graphs, _, _, _, live, pool, pinned = new
        print(f"| {order} | {budget} | {old[0]:.3f} | {warm:.3f} | {warm/old[0]-1:+.1%} | "
              f"{first:.3f} | {graphs} | {live:.2f} | {pool:g} | {pinned:g} |")
