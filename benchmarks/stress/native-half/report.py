"""Validate resident half arithmetic runs and join separate CUDA profiles."""

import csv
import sqlite3
import sys
from pathlib import Path
from statistics import median

KEYS = "op m k n storage accumulator".split()
TRIALS = KEYS + "round trial ns upload_bytes download_bytes max_abs rmse dispatch".split()
EDGES = "storage even_tie odd_tie overflow native_sum float32_sum".split()
PROFILE = KEYS + ["launches", "names"]


def key(r):
    return tuple(r[k] for k in KEYS)


def parse(path, prefix, fields):
    log = path.read_text()
    if "test result: ok. 1 passed" not in log:
        raise ValueError(f"incomplete run in {path}")
    lines = [s.split(prefix, 1)[1] for s in log.splitlines() if prefix in s]
    return list(csv.DictReader(lines, fieldnames=fields))


def save(path, fields, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def profile(rows, db):
    copies = iter(db.execute("""
        SELECT start,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind=2 AND bytes>4 ORDER BY start
    """))
    kernels = list(db.execute("""
        SELECT k.start,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName=s.id ORDER BY k.start
    """))
    # Exclude device initialization. The last allocation before the first
    # input transfer owns that input. Count subsequent stream allocations
    # and frees through each output copy, including alignment padding.
    first = db.execute("SELECT min(start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1").fetchone()[0]
    events = list(db.execute("""
        SELECT start,bytes,memoryOperationType FROM CUDA_GPU_MEMORY_USAGE_EVENTS
        WHERE memKind=2 AND streamId IS NOT NULL ORDER BY start
    """))
    anchor = max(t for t, _, op in events if t < first and op == 0)
    events = iter(e for e in events if e[0] >= anchor)
    event = next(events)
    live = 0
    start = 0
    for r in rows:
        remaining = int(r["download_bytes"])
        while remaining > 0:
            end, size = next(copies)
            remaining -= size
        if remaining not in (0, -2):
            raise ValueError(f"unexpected output copy length at {key(r)}")
        names = [s for t, s in kernels if start <= t < end]
        if not names or (r["dispatch"] != "cuBLAS_SGEMM" and names != [r["dispatch"]]):
            raise ValueError((key(r), names, r["dispatch"]))
        peak = 0
        while event and event[0] < end:
            _, size, op = event
            live += size if op == 0 else -size
            if op == 0:
                peak = max(peak, live)
            event = next(events, None)
        yield dict(zip(KEYS, key(r)), launches=len(names), names=" ".join(names), live_bytes=peak)
        start = end
    if next(copies, None) or any(t >= start for t, _ in kernels):
        raise ValueError("unexpected extra CUDA events")


def main(path):
    if (path / "time.log").exists():
        save(path / "trials.csv", TRIALS, parse(path / "time.log", "half261,", TRIALS))
        save(path / "edges.csv", EDGES, parse(path / "time.log", "edge261,", EDGES))
    trials = read(path / "trials.csv")
    edges = read(path / "edges.csv")
    if {r["storage"] for r in edges} != {"Float16", "BFloat16"}:
        raise ValueError("missing edge checks")
    if (path / "half.sqlite").exists():
        with sqlite3.connect((path / "half.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
            rows = list(profile(parse(path / "trace.log", "half261,", TRIALS), db))
        save(path / "kernels.csv", PROFILE, [{f: r[f] for f in PROFILE} for r in rows])
        save(path / "allocations.csv", KEYS + ["live_bytes"],
             [dict(zip(KEYS, key(r)), live_bytes=r["live_bytes"]) for r in rows])
    elif (path / "trace.log").exists():
        columns = KEYS + ["live_bytes"]
        save(path / "allocations.csv", columns, parse(path / "trace.log", "live261,", columns))
    peaks = {key(r): int(r["live_bytes"]) for r in read(path / "allocations.csv")}
    profiles = {}
    if (path / "kernels.csv").exists():
        profiles = {key(r): r for r in read(path / "kernels.csv")}
    groups = {}
    for r in trials:
        groups.setdefault(key(r), []).append(r)
    if len(groups) != 42 or (profiles and profiles.keys() != groups.keys()):
        raise ValueError("incomplete matrix")
    medians = {k: median(int(r["ns"]) for r in rows) for k, rows in groups.items()}
    fields = KEYS + "median_ns speedup_vs_f32 upload_bytes download_bytes logical_peak_bytes live_bytes max_abs rmse dispatch".split()
    with (path / "comparison.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        for k, rows in groups.items():
            if len(rows) != 27 or {(int(r["round"]), int(r["trial"])) for r in rows} != {
                (i, j) for i in range(3) for j in range(9)
            }:
                raise ValueError(f"incomplete trials at {k}")
            (up, down, error, rmse, dispatch), = {
                (int(r["upload_bytes"]), int(r["download_bytes"]), float(r["max_abs"]),
                 float(r["rmse"]), r["dispatch"]) for r in rows
            }
            ref = (*k[:4], "Float32", "Float32" if k[0] == "matmul" else "none")
            if k == ref and error:
                raise ValueError(f"unexpected Float32 error at {k}")
            ratio = round(medians[ref] / medians[k], 4)
            if peaks[k] < up + down:
                raise ValueError((k, peaks[k], up + down))
            writer.writerow([*k, medians[k], ratio, up, down, up + down, peaks[k], error, rmse, dispatch])
            print(*k, medians[k], ratio, up + down, error, rmse, dispatch)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
