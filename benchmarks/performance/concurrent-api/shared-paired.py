"""Aggregate the alternating #273 and #274 benchmark rounds."""

import csv
import sys
from pathlib import Path

from summary import summarize

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    (
        "round",
        "revision",
        "path",
        "clients",
        "calls",
        "qps",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "wait_ms",
        "wait_p95_ms",
        "held_ms",
        "wait_pct",
        "worker_busy_pct",
        "gpu_pct",
        "vram_mib",
        "rss_mib",
    )
)
for folder in sorted(root.iterdir()):
    if not folder.is_dir():
        continue
    run, revision = folder.name.split("-")
    for mode, levels in (("c", [2]), ("ch", [1, 2, 4])):
        for n in levels:
            result = summarize(folder / mode / str(n), n)
            out.writerow((run, revision, mode, n, *(round(x, 6) for x in result)))
