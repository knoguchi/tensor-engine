"""Verify TE's physical counters against a separate CUDA memory trace."""

import csv
import sqlite3
import sys
from pathlib import Path
from statistics import median

SIZES = {
    "fixed_small": [4096] * 3,
    "fixed_large": [221184] * 3,
    "alternating": [4096, 24576, 221184],
}


def read(path):
    lines = Path(path).read_text().splitlines()
    header = next(s[s.index("case,pattern,") :] for s in lines if "case,pattern," in s)
    return list(csv.DictReader([header, *(s for s in lines if s.startswith("pool,"))]))


def verify(trials, database):
    db = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    uploads = list(
        db.execute(
            "SELECT start,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 ORDER BY start"
        )
    )
    # Each fresh Device allocates a four-byte status word. Exclude its
    # private scratch and count only the known graph buffer capacities.
    events = list(
        db.execute(
            "SELECT start,bytes,memoryOperationType FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE memKind=2 AND streamId IS NOT NULL ORDER BY start"
        )
    )
    boundaries = [i for i, (_, size, op) in enumerate(events) if size == 4 and op == 0]
    if len(boundaries) != len(trials) or len(uploads) != 102 * len(trials):
        raise ValueError("unexpected device or upload count")
    boundaries.append(len(events))
    for i, row in enumerate(trials):
        sizes = [4 * n for n in SIZES[row["pattern"]]]
        copies = uploads[i * 102 : (i + 1) * 102]
        if [size for _, size in copies] != sizes * 34:
            raise ValueError("unexpected upload order")
        # Last warmup's output download starts after both allocations.
        cutoff = db.execute(
            "SELECT min(start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 AND start>?",
            (copies[8][0],),
        ).fetchone()[0]
        live = peak = count = 0
        for time, size, op in events[boundaries[i] : boundaries[i + 1]]:
            if size not in sizes:
                continue
            live += size if op == 0 else -size
            peak = max(peak, live)
            if not op and time > cutoff:
                count += 1
        if (
            live
            or peak != int(row["peak_reserved_bytes"])
            or count != int(row["allocations"])
        ):
            raise ValueError(f"round {i}: live={live} peak={peak} count={count} {row}")
    db.close()


def report(database, *logs):
    samples = [read(log) for log in logs]
    verify(samples[0], database)
    out = csv.DictWriter(sys.stdout, ["run", *samples[0][0]], lineterminator="\n")
    out.writeheader()
    for run, rows in enumerate(samples):
        if len(rows) != 27:
            raise ValueError("incomplete measurement")
        for a, b in zip(samples[0], rows):
            if any(a[k] != b[k] for k in a if k != "median_cycle_ns"):
                raise ValueError("allocation or plan counters changed")
            out.writerow(dict(b, run=run))
    for pattern in SIZES:
        for policy in ("disabled", "pooled", "tight"):
            ns = [
                int(r["median_cycle_ns"])
                for rows in samples
                for r in rows
                if r["pattern"] == pattern and r["policy"] == policy
            ]
            print(pattern, policy, median(ns), min(ns), max(ns), file=sys.stderr)


if __name__ == "__main__":
    report(*sys.argv[1:])
