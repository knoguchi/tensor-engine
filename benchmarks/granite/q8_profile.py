"""Extract Q8 prefill kernel durations from a single-session Nsight Systems export."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sqlite3
import sys


def prefill(rows):
    """A prompt has q8_matrix calls. Single-token graph launches do not."""
    batch = []
    for row in rows:
        name = row[0]
        if name == "q8_embed":
            if batch:
                raise ValueError("missing token_top1")
            batch = [row]
        elif batch:
            batch.append(row)
            if name == "token_top1":
                if any(item[0] in ("q8_matrix", "q81_matrix") for item in batch):
                    yield batch
                batch = []
    if batch:
        raise ValueError("incomplete kernel trace")


def write_profile(db, output):
    rows = db.execute("""
        SELECT value, start, end, gridX, gridY, gridZ, registersPerThread
        FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName = id
        ORDER BY start
    """)
    batches = iter(prefill(rows))
    next(batches, None)  # full warmup
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["pass", "kernel", "grid_x", "grid_y", "grid_z",
                     "regs", "calls", "total_ns"])
    measured = 0
    for measured, batch in enumerate(batches, 1):
        times = defaultdict(list)
        for name, start, end, *dims in batch:
            times[name, *dims].append(end - start)
        for key, durations in times.items():
            writer.writerow([measured, *key, len(durations), sum(durations)])
    if not measured:
        raise ValueError("expected warmup and measured Q8 prompts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        write_profile(conn, sys.stdout)
