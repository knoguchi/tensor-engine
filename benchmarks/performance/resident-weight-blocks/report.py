"""Normalize hardware test logs and compare per-path medians."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
columns = [
    "device",
    "rows",
    "distinct",
    "stride",
    "state",
    "path",
    "trial",
    "elapsed_ns",
    "selection_ns",
    "source_bytes",
    "disk_bytes",
    "h2d_bytes",
    "d2h_bytes",
    "host_payload_peak",
    "device_live_peak",
    "index_workspace",
    "graph_peak",
]
times = defaultdict(list)
records = []
for device, file in zip(("metal", "cuda"), sys.argv[1:], strict=True):
    log = Path(file).read_text()
    if "test result: ok." not in log:
        raise ValueError(f"unfinished test in {file}")
    for line in log.splitlines():
        if "resident246," not in line:
            continue
        row = [device, *line.split("resident246,", 1)[1].split(",")]
        if len(row) != len(columns):
            raise ValueError(row)
        records.append(row)
        times[tuple(row[:6])].append(list(map(int, row[6:])))
if len(times) != 96:
    raise ValueError("expected both paths for 24 configurations on two GPUs")
with (here / "trials.csv").open("w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(columns)
    w.writerows(records)
with (here / "medians.csv").open("w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(columns[:6] + columns[7:])
    for key, runs in times.items():
        if sorted(run[0] for run in runs) != list(range(1, 8)):
            raise ValueError(key)
        w.writerow([*key, *[median(v) for v in list(zip(*runs))[1:]]])
