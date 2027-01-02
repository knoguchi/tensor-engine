"""Count weight DMAs in the two-caller cold-start Nsight profiles."""

import csv
import sqlite3
import sys
from pathlib import Path

# Identity bank: 512x512 Float32. Each host input is 1024x512 Float32.
# No other H2D payload size equals the bank in this graph.
weight_bytes = 512 * 512 * 4
root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(("revision", "path", "source", "weight_dma_calls", "weight_bytes"))
for version in (273, 274):
    profile = root / f"trace-{version}-c" / "run.sqlite"
    with sqlite3.connect(profile.resolve().as_uri() + "?mode=ro", uri=True) as db:
        copies = dict(
            db.execute(
                "SELECT bytes, count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                "WHERE copyKind = 1 GROUP BY bytes"
            )
        )
    if not copies.get(2 * weight_bytes):
        raise ValueError(f"Missing input batches in {profile}")
    count = copies.get(weight_bytes, 0)
    out.writerow((version, "c", "Nsight", count, count * weight_bytes))
    log = root / f"audit-{version}" / "server.log"
    markers = [
        int(line.split(",")[1])
        for line in log.read_text().splitlines()
        if line.startswith("TE_WEIGHT_DMA,")
    ]
    if not markers or set(markers) != {weight_bytes}:
        raise ValueError(f"Missing or invalid transfer markers in {log}")
    out.writerow((version, "ch", "CUDA upload markers", len(markers), sum(markers)))
