"""Pair warmed timings with CUDA launch counts from a separate process."""

import csv
import sqlite3
import sys
from pathlib import Path
from statistics import median

KEYS = "rows height width maps fused".split()
COLUMNS = KEYS + "round trial ns graph_steps session_peak_bytes max_abs".split()


def parse(path):
    log = path.read_text()
    if "test result: ok. 1 passed" not in log:
        raise ValueError(f"incomplete run in {path}")
    lines = [s.split("stencil259,", 1)[1] for s in log.splitlines() if "stencil259," in s]
    return list(csv.DictReader(lines, fieldnames=COLUMNS))


def key(row):
    return tuple(row[k] for k in KEYS)


def trace(rows, db):
    copies = iter(db.execute("""
        SELECT start,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind=2 AND bytes>4 ORDER BY start
    """))
    kernels = list(db.execute("""
        SELECT k.start,s.value,k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName ORDER BY k.start
    """))
    # Use allocation events only. Release events report utilization before
    # the free and can refer to an output from the preceding measurement.
    allocations = list(db.execute("""
        SELECT start, localMemoryPoolUtilizedSize, localMemoryPoolSize
        FROM CUDA_GPU_MEMORY_USAGE_EVENTS
        WHERE memoryOperationType=0 AND localMemoryPoolAddress IS NOT NULL
        ORDER BY start
    """))
    # Establish boundaries with the two validation readbacks per graph.
    # CUDA may split one large copy into multiple transfers.
    start = 0
    observed = {}
    for row in rows:
        fields = int(row["rows"]) * int(row["height"]) * int(row["width"])
        remaining = 2 * fields * 4
        while remaining > 0:
            end, size = next(copies)
            remaining -= size
        if remaining:
            raise ValueError(f"misaligned readback at {key(row)}")
        names = [name for t, name, _ in kernels if start <= t < end]
        gpu_ns = sum(ns for t, _, ns in kernels if start <= t < end)
        active = [(used, size) for t, used, size in allocations if start <= t < end]
        if not active:
            raise ValueError(f"no pool allocation events at {key(row)}")
        used, reserved = map(max, zip(*active))
        fused = row["fused"] == "true"
        if len(names) != int(row["graph_steps"]) or names.count("expression_stencil") != int(fused):
            raise ValueError((key(row), names))
        observed[key(row)] = names, gpu_ns, used, reserved
        start = end
    if len(observed) != 40 or next(copies, None) or any(t >= start for t, _, _ in kernels):
        raise ValueError("incomplete CUDA trace")
    return observed


def main(folder):
    samples = parse(folder / "time.log")
    with sqlite3.connect((folder / "stencil.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        launches = trace(parse(folder / "trace.log"), db)
    with (folder / "trials.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(samples)
    if {key(r) for r in samples} != set(launches):
        raise ValueError("timing and tracing cases differ")
    expected = {(i, j) for i in range(4) for j in range(9)}
    with (folder / "comparison.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(KEYS + "median_ns graph_steps launches session_peak_bytes max_abs gpu_kernel_ns cuda_pool_used_bytes cuda_pool_reserved_bytes kernels".split())
        for case, (names, gpu_ns, used, reserved) in launches.items():
            rows = [r for r in samples if key(r) == case]
            if len(rows) != len(expected) or {(int(r["round"]), int(r["trial"])) for r in rows} != expected:
                raise ValueError(f"incomplete timings for {case}")
            steps, = {int(r["graph_steps"]) for r in rows}
            peak, = {int(r["session_peak_bytes"]) for r in rows}
            error = max(float(r["max_abs"]) for r in rows)
            if error or steps != len(names) or peak <= 0:
                raise ValueError(case)
            ns = median(int(r["ns"]) for r in rows)
            w.writerow([*case, ns, steps, len(names), peak, error, gpu_ns, used, reserved, " ".join(names)])
            print(*case, ns, len(names), peak)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
