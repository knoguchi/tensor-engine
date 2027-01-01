"""Join untraced resident times and independent CUDA allocation traces."""

import csv
import sqlite3
import sys
from pathlib import Path
from statistics import median

KEY = "m k n density_permille".split()
PREP = KEY + "nnz empty_rows dense_bytes csr_bytes coo_bytes csr_ns coo_ns coo_to_csr_ns".split()
TIMES = KEY + "format round trial ns lhs_upload_ns logical_peak_bytes max_abs".split()


def parse(path, prefix, fields):
    log = path.read_text()
    if "test result: ok. 1 passed" not in log:
        raise ValueError(f"incomplete run in {path}")
    lines = [s.split(prefix, 1)[1] for s in log.splitlines() if prefix in s]
    return list(csv.DictReader(lines, fieldnames=fields))


def key(r):
    return tuple(r[k] for k in KEY)


def save(path, columns, records):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def allocations(rows, db):
    copies = iter(db.execute("""
        SELECT start,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind=2 AND bytes>4 ORDER BY start
    """))
    first = db.execute("SELECT min(start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1").fetchone()[0]
    events = list(db.execute("""
        SELECT start,bytes,memoryOperationType FROM CUDA_GPU_MEMORY_USAGE_EVENTS
        WHERE memKind=2 AND streamId IS NOT NULL ORDER BY start
    """))
    # Exclude device setup allocations. The RHS upload opens each pair,
    # then only the LHS and output are replaced between dense and CSR.
    start = max(t for t, _, op in events if t < first and op == 0)
    events = iter(row for row in events if row[0] >= start)
    event = next(events)
    live = 0
    observed = {}
    for row in rows:
        remaining = 4 * int(row["m"]) * int(row["n"])
        while remaining > 0:
            end, size = next(copies)
            remaining -= size
        if remaining:
            raise ValueError("misaligned output copy")
        peak = 0
        while event and event[0] < end:
            _, size, op = event
            live += size if op == 0 else -size
            if op == 0:
                peak = max(peak, live)
            event = next(events, None)
        if peak < int(row["logical_peak_bytes"]):
            raise ValueError((key(row), row["format"], peak, row["logical_peak_bytes"]))
        observed[key(row), row["format"]] = peak
    if len(observed) != 40 or next(copies, None):
        raise ValueError("incomplete memory trace")
    return observed


def main(path):
    if (path / "time.log").exists():
        prep = parse(path / "time.log", "prep260,", PREP)
        timings = parse(path / "time.log", "sparse260,", TIMES)
        save(path / "preparation.csv", PREP, prep)
        save(path / "trials.csv", TIMES, timings)
    else:
        with (path / "preparation.csv").open() as f:
            prep = list(csv.DictReader(f))
        with (path / "trials.csv").open() as f:
            timings = list(csv.DictReader(f))
    peaks = {}
    if (path / "sparse.sqlite").exists():
        trace = parse(path / "trace.log", "sparse260,", TIMES)
        with sqlite3.connect((path / "sparse.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
            peaks = allocations(trace, db)
        save(path / "allocations.csv", KEY + ["format", "live_bytes"],
             [dict(zip(KEY, k), format=fmt, live_bytes=v) for (k, fmt), v in peaks.items()])
    elif (path / "allocations.csv").exists():
        with (path / "allocations.csv").open() as f:
            peaks = {(key(r), r["format"]): int(r["live_bytes"]) for r in csv.DictReader(f)}
    if len({key(r) for r in prep}) != 20 or len(timings) != 1440:
        raise ValueError("incomplete runs")
    columns = KEY + "dense_ns csr_ns speedup dense_upload_ns csr_upload_ns dense_peak_bytes csr_peak_bytes dense_cuda_live_bytes csr_cuda_live_bytes max_abs".split()
    with (path / "comparison.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        for p in prep:
            times, uploads, logical, live = [], [], [], []
            for fmt in ("dense", "csr"):
                rows = [r for r in timings if key(r) == key(p) and r["format"] == fmt]
                if {(int(r["round"]), int(r["trial"])) for r in rows} != {(i, j) for i in range(4) for j in range(9)}:
                    raise ValueError("incomplete sample matrix")
                peak, = {int(r["logical_peak_bytes"]) for r in rows}
                expected = int(p[fmt + "_bytes"]) + 4 * (int(p["m"]) + int(p["k"])) * int(p["n"])
                if peak != expected or any(float(r["max_abs"]) != 0 for r in rows):
                    raise ValueError((key(p), fmt))
                times.append(median(int(r["ns"]) for r in rows))
                uploads.append(median(int(r["lhs_upload_ns"]) for r in rows if r["trial"] == "0"))
                logical.append(peak)
                live.append(peaks[key(p), fmt] if peaks else "")
            ratio = round(times[0] / times[1], 4)
            w.writerow([*key(p), *times, ratio, *uploads, *logical, *live, 0])
            print(*key(p), *times, ratio, *logical, *live)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
