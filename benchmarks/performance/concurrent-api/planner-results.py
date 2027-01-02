"""Summarize measured placement and payload traffic alongside request timing."""

import csv
import sys
from pathlib import Path
from statistics import mean

from summary import read, summarize

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    [
        "case",
        "mode",
        "path",
        "clients",
        "calls",
        "qps",
        "mean_ms",
        "p95_ms",
        "cpu_steps",
        "gpu_steps",
        "upload_bytes",
        "download_bytes",
        "calibrated_calls",
        "wait_ms",
        "gpu_pct",
        "peak_vram_mib",
    ]
)
cases = [("dense", "calibrated", root / "dense", 1024, (1, 2, 4, 8, 16, 32))]
for folder in sorted((root / "paired").iterdir()):
    round_id, mode = folder.name.split("-")
    cases.append((f"dense-{round_id}", mode, folder, 1024, (2,)))
for mode in ("control", "calibrated"):
    cases.append(("tiny", mode, root / "tiny" / mode, 1, (1, 2, 4)))
for case, mode, folder, rows, levels in cases:
    expected_steps = 32 if rows == 1024 else 1
    for path in ("c", "ch"):
        for level in levels:
            trial = folder / path / str(level)
            timing = summarize(trial, level, rows)
            placement = read(trial / "placement.csv")
            if len(placement) != timing[0] or any(
                cpu + gpu != expected_steps for cpu, gpu, *_ in placement
            ):
                raise ValueError(f"incomplete placement for {trial}")
            out.writerow(
                [
                    case,
                    mode,
                    path,
                    level,
                    timing[0],
                    *[round(timing[i], 6) for i in (1, 2, 4)],
                    *[round(mean(x[i] for x in placement), 6) for i in range(4)],
                    sum(x[4] for x in placement),
                    *[round(timing[i], 6) for i in (6, 11, 12)],
                ]
            )
