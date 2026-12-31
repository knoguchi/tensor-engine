"""Compare Metal traces and saved checkpoints. Run from the repository root."""

import csv
import re
import sys
from pathlib import Path

from metal_metrics import errors, timings

here = Path(__file__).parent
old, new, trace = map(Path, sys.argv[1:])


def counts(samples):
    # The wind harness runs one warm-up plus ten measured loops. The weather
    # harness releases four models after every trajectory.
    assert (
        len(samples) == 5
        and samples[0][0] == 2816
        and all(n == 1200 for n, _ in samples[1:])
    )
    assert samples[0][1] % 11 == 0
    return {"wind": samples[0][1] // 11, "weather": sum(v for _, v in samples[1:])}


with (here / "metal-179-dispatches.csv").open() as f:
    baseline = counts(
        [(int(r["calls"]), int(r["dispatches"])) for r in csv.DictReader(f)]
    )
events = [
    (int(n), int(v))
    for n, v in re.findall(
        r"metal,model=\d+,calls=(\d+),dispatches=(\d+)", trace.read_text()
    )
]
assert len(events) == 13
dispatches = counts(events[:5])
for i in (5, 9):
    assert counts([events[0], *events[i : i + 4]]) == dispatches


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "case",
        "before_ms",
        "after_ms",
        "time_saved_pct",
        "before_dispatches",
        "after_dispatches",
        "dispatches_saved_pct",
        "before_host_bytes",
        "after_host_bytes",
        "before_device_bytes",
        "after_device_bytes",
        "max_abs",
    ]
)
for case, err in errors(old, new).items():
    a, h, d = timings(here / "simulation-times.csv", case)
    b, j, e = timings(new / "mac-metal.csv", case)
    writer.writerow(
        [
            case,
            f"{a:.4f}",
            f"{b:.4f}",
            f"{100 * (1 - b / a):.2f}",
            baseline[case],
            dispatches[case],
            f"{100 * (1 - dispatches[case] / baseline[case]):.2f}",
            h,
            j,
            d,
            e,
            err,
        ]
    )
