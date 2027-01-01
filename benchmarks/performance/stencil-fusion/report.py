"""Join untraced wall times with a separate Nsight Systems CUDA trace."""

import csv
import sqlite3
import sys
from pathlib import Path


def report(log, database):
    lines = Path(log).read_text().splitlines()
    header = next(line[line.index("case,n,") :] for line in lines if "case,n," in line)
    trials = list(
        csv.DictReader(
            [header, *(line for line in lines if line.startswith("stencil,"))]
        )
    )
    db = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    copies = iter(
        db.execute(
            "SELECT start,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 AND bytes>4 ORDER BY start"
        )
    )
    # Only asynchronous device allocations on the graph stream. The
    # pre-existing device state stays live through the entire experiment.
    events = list(
        db.execute(
            "SELECT start,bytes,memoryOperationType FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE memKind=2 AND streamId IS NOT NULL ORDER BY start"
        )
    )
    first = db.execute(
        "SELECT min(start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1"
    ).fetchone()[0]
    # The first input allocation immediately precedes its upload.
    start = max(t for t, _, op in events if t < first and op == 0)
    events = iter(row for row in events if row[0] >= start)
    event = next(events)
    live = 0
    writer = csv.DictWriter(
        sys.stdout,
        [*trials[0], "cuda_launches", "peak_allocated_bytes", "kernel_names"],
        lineterminator="\n",
    )
    writer.writeheader()
    for trial in trials:
        remaining = 4 * int(trial["n"])
        while remaining > 0:
            end, size = next(copies)
            remaining -= size
        if remaining:
            raise ValueError("readback does not match output shape")
        names = [
            name
            for (name,) in db.execute(
                "SELECT s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.start<? ORDER BY k.start",
                (start, end),
            )
        ]
        # One placement probe, three warmups, eleven timed submissions.
        count, rem = divmod(len(names), 15)
        if rem or not count or names[:count] * 15 != names:
            raise ValueError(f"unexpected launch sequence: {names}")
        peak = 0
        while event[0] < end:
            _, size, op = event
            live += size if op == 0 else -size
            # Ignore trailing frees from the previous case at the boundary.
            if op == 0:
                peak = max(peak, live)
            event = next(events)
        # The caller keeps three inputs live. The separate path allocates
        # two gather outputs and the final expression output concurrently.
        separate = trial["variant"] == "separate"
        expected = 4 * int(trial["n"]) * (6 if separate else 4)
        if count != int(trial["graph_ops"]) or names[:count] != (
            ["gather_32", "gather_32", "expression_map"]
            if separate
            else ["expression_stencil"]
        ):
            raise ValueError(f"unexpected kernels {names[:count]}")
        if peak != expected or peak < int(trial["peak_device_bytes"]):
            raise ValueError(f"unexpected allocation peak {peak}, expected {expected}")
        writer.writerow(
            dict(
                trial,
                cuda_launches=count,
                peak_allocated_bytes=peak,
                kernel_names=" ".join(names[:count]),
            )
        )
        start = end
    if next(copies, None) or len(trials) != 6:
        raise ValueError("incomplete sweep")


if __name__ == "__main__":
    report(*sys.argv[1:])
