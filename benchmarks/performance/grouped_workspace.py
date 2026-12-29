"""Compare grouped chain times and isolate synchronization after the output copy."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

from grouped_chain import measurements
from grouped_pipeline import MIB


def results(directory, history):
    def times(path):
        return {(r, n): m["sum"] for r, n, m in measurements(path, reduced=True)}

    fused, auto = (times(history / f"grouped-pr{i}") for i in (63, 64))
    for key, (ms, h, d) in times(directory).items():
        if fused[key][1:] != (h, d) or auto[key][1:] != (h, d):
            raise ValueError("transfer volume changed")
        yield *key, fused[key][0], auto[key][0], ms


def phases(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        copies = db.execute("""
            SELECT start, end, correlationId, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=2 ORDER BY start
        """).fetchall()
        pool = db.execute("""
            SELECT 1 FROM sqlite_master WHERE name='CUDA_GPU_MEMORY_POOL_EVENTS'
        """).fetchone()
        # Three depths with one warmup and five timed iterations each.
        large = [i for i, c in enumerate(copies) if c[3] == 8 * MIB]
        if len(large) != 18:
            raise ValueError("expected 18 outputs at 4096 rows")
        for i in large[7:12]:
            start, end, cid, _ = copies[i]
            previous, status = copies[i - 1], copies[i + 1]
            if previous[3] != 4 or status[3] != 4:
                raise ValueError("missing ID status")
            first, last, products = db.execute("""
                SELECT min(k.start), max(k.end), sum(s.value IN ('q81_grouped','q81_grouped_sum'))
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE k.start>=? AND k.end<=?
            """, (previous[1], start)).fetchone()
            if products != 4:
                raise ValueError("expected four grouped products")
            sync, stop, sync_id = db.execute("""
                SELECT r.start, r.end, r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON s.id=r.nameId WHERE s.value='cuStreamSynchronize'
                AND r.correlationId>? AND r.correlationId<? ORDER BY r.start LIMIT 1
            """, (cid, status[2])).fetchone()
            allocs, = db.execute("""
                SELECT count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                WHERE s.value='cuMemAllocAsync' AND r.correlationId BETWEEN ? AND ?
            """, (previous[2], cid)).fetchone()
            before = after = None
            if pool:
                before, = db.execute("""
                    SELECT localMemoryPoolSize FROM CUDA_GPU_MEMORY_USAGE_EVENTS
                    WHERE correlationId<? ORDER BY start DESC LIMIT 1
                """, (cid,)).fetchone()
                after, = db.execute("""
                    SELECT localMemoryPoolSize FROM CUDA_GPU_MEMORY_POOL_EVENTS
                    WHERE operationType=3 AND correlationId=?
                """, (sync_id,)).fetchone()
            yield last - first, end - start, stop - sync, stop - end, allocs, before, after


def extract(paths, output):
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("run", "iteration", "gpu_ns", "copy_ns", "sync_ns", "tail_ns",
                         "allocs", "pool_before_bytes", "pool_after_bytes"))
        for run, path in zip(("63", "64", "transient", "workspace"), paths, strict=True):
            for i, sample in enumerate(phases(path), 1):
                writer.writerow((run, i, *sample))


def profile(path):
    with path.open() as f:
        records = list(csv.DictReader(f))
    for run in ("63", "64", "transient", "workspace"):
        rows = [r for r in records if r["run"] == run]
        if [r["iteration"] for r in rows] != list("12345"):
            raise ValueError("incomplete trace")
        def mid(key, unit):
            return median(int(r[key]) for r in rows) / unit

        times = [mid(k, 1e6) for k in ("gpu_ns", "copy_ns", "sync_ns", "tail_ns")]
        pool = [mid(k, MIB) if rows[0][k] else None
                for k in ("pool_before_bytes", "pool_after_bytes")]
        yield run, *times, mid("allocs", 1), *pool


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--traces", type=Path, nargs=4, metavar=("PR63", "PR64", "TRANSIENT", "WORKSPACE"))
    args = parser.parse_args()
    path = args.directory / "phases.csv"
    if args.traces:
        extract(args.traces, path)
    print("| Rows | Stages | #63 ms | #64 ms | #65 ms | vs #63 | vs #64 |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r, n, a, b, c in results(args.directory, Path(__file__).parent / "history"):
        print(f"| {r} | {n} | {a:.3f} | {b:.3f} | {c:.3f} | {c/a-1:+.2%} | {c/b-1:+.2%} |")
    if path.exists():
        print("\n| Run | GPU ms | Copy ms | Sync ms | Tail ms | Allocations | Pool MiB before → after |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for run, gpu, copy, sync, tail, allocs, before, after in profile(path):
            pool = "unavailable" if before is None else f"{before:g} → {after:g}"
            print(f"| {run} | {gpu:.3f} | {copy:.3f} | {sync:.3f} | {tail:.3f} | {allocs:g} | {pool} |")
