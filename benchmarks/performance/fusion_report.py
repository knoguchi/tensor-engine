"""Join untraced wall times with a separate Nsight Systems CUDA trace."""

import csv
import sqlite3
import sys
from pathlib import Path


def report(log, database):
    lines = Path(log).read_text().splitlines()
    header = next(line[line.index("case,") :] for line in lines if "case," in line)
    trials = list(
        csv.DictReader(
            [
                header,
                *(
                    line
                    for line in lines
                    if line.startswith(("stencil,", "rms,", "scan,"))
                ),
            ]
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
        scan = trial["case"] == "scan"
        if scan:
            # Final state, every projection, and unchanged initial state.
            remaining = (
                4
                * int(trial["batch"])
                * int(trial["columns"])
                * (2 * int(trial["rows"]) + int(trial["steps"]))
            )
        elif trial["case"] == "rms":
            lines = int(trial["lines"]) * int(trial["rows"])
            width = int(trial["width"])
            remaining = 4 * lines * width
        else:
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
        # Direct scans omit the graph placement probe.
        runs = 14 if scan else 15
        count, rem = divmod(len(names), runs)
        if rem or not count or names[:count] * runs != names:
            raise ValueError(f"unexpected launch sequence: {names}")
        peak = 0
        while event[0] < end:
            _, size, op = event
            live += size if op == 0 else -size
            # Ignore trailing frees from the previous case at the boundary.
            if op == 0:
                peak = max(peak, live)
            event = next(events)
        if scan:
            expected = int(trial["logical_peak_bytes"])
            valid = names[:count] == ["rank_one_scan_f32"] * int(trial["enqueues"])
        elif trial["case"] == "rms":
            fused = trial["fusion"] == "RmsNorm"
            # Two full arrays plus a shared vector. The baseline also
            # materializes a single sum per line on the graph stream.
            expected = 4 * (2 * lines * width + width + (0 if fused else lines))
            if fused:
                valid = names[:count] == ["expression_rms_norm"]
            else:
                valid = names[:count] in (
                    ["expression_long_sum", "expression_join_sums", "expression_map"],
                    ["expression_long_sum", "expression_map"],
                    ["expression_warp_sum", "expression_map"],
                )
        else:
            separate = trial["variant"] == "separate"
            expected = 4 * int(trial["n"]) * (6 if separate else 4)
            valid = names[:count] == (
                ["gather_32", "gather_32", "expression_map"]
                if separate
                else ["expression_stencil"]
            )
        if not valid:
            raise ValueError(f"unexpected kernels {names[:count]}")
        if peak != expected or peak < int(trial.get("peak_device_bytes", 0)):
            raise ValueError(f"unexpected allocation peak {peak}, expected {expected}")
        writer.writerow(
            dict(
                trial,
                cuda_launches=count,
                peak_allocated_bytes=peak,
                kernel_names=names[0] if scan else " ".join(names[:count]),
            )
        )
        start = end
    if (
        next(copies, None)
        or len(trials) != {"rms": 14, "stencil": 6, "scan": 8}[trials[0]["case"]]
    ):
        raise ValueError("incomplete sweep")


if __name__ == "__main__":
    report(*sys.argv[1:])
