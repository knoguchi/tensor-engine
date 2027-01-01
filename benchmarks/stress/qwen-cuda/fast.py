"""Summarize fixed-continuation runs and compare to saved TE predictions."""

import csv
import sys
from pathlib import Path
from statistics import median

root, reference = map(Path, sys.argv[1:])


def read(path):
    return [tuple(map(int, s.split())) for s in path.read_text().splitlines()]


out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    [
        "prompt",
        "bf16_mib",
        "round",
        "run",
        "prefill_ns",
        "decode_16_ns",
        "matching_ids",
        "predictions",
    ]
)
for n in [32, 33, 34, 128, 512, 1024]:
    expected = [x for _, x in read(reference / f"{n}-512-1-both.out")[:17]]
    for mib in (0, 96):
        pp, tg = [], []
        matches = 0
        for r in range(1, 9 if n == 128 else 3):
            rows = read(root / f"{n}-{mib}-{r}.out")
            assert len(rows) == 102
            for i in range(6):
                times, ids = zip(*rows[17 * i : 17 * (i + 1)])
                count = sum(x == y for x, y in zip(ids, expected, strict=True))
                matches += count
                out.writerow(
                    [
                        n,
                        mib,
                        r,
                        i,
                        *[times[0], sum(times[1:])],
                        count,
                        " ".join(map(str, ids)),
                    ]
                )
                if i:
                    pp.append(times[0])
                    tg.append(sum(times[1:]))
        print(
            n,
            mib,
            round(n * 1e9 / median(pp)),
            round(16e9 / median(tg)),
            matches,
            r * 102,
            file=sys.stderr,
        )
