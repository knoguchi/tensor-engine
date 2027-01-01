"""Compare every prediction, including cold runs. Time warm runs only."""

import csv
import re
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    [
        "prompt",
        "budget_mib",
        "variant",
        "prefill_tps",
        "decode_tps",
        "matches",
        "graphs",
        "hits",
        "scans",
    ]
)
for n, m in sorted(
    {tuple(map(int, p.stem.split("-")[:2])) for p in root.glob("*.out")}
):
    expected = None
    for v in ("base", "batch", "both"):
        pp, tg = [], []
        matches = 0
        stats = []
        for r in range(1, 5):
            p = root / f"{n}-{m}-{r}-{v}.out"
            lines = [
                list(map(int, line.split())) for line in p.read_text().splitlines()
            ]
            if len(lines) != 6 * 17:
                raise ValueError(p)
            for i in range(0, len(lines), 17):
                times, tokens = zip(*lines[i : i + 17])
                if expected is None:
                    expected = tokens
                matches += sum(a == b for a, b in zip(tokens, expected))
                if i:
                    pp.append(times[0])
                    tg.append(sum(times[1:]))
            stats.append(
                list(
                    map(
                        int,
                        re.search(
                            r"device_graphs: (\d+), plan_hits: (\d+), scan_dispatches: (\d+)",
                            p.with_suffix(".err").read_text(),
                        ).groups(),
                    )
                )
            )
        out.writerow(
            [
                n,
                m,
                v,
                round(n * 1e9 / median(pp)),
                round(16e9 / median(tg)),
                matches,
                *map(median, zip(*stats)),
            ]
        )
        if matches != 408:
            print(f"prediction mismatch {n} {m} {v}", file=sys.stderr)
