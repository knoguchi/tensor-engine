"""Extract and summarize H2D overlap on the input queue in a CUDA trace."""
import csv
import sqlite3
import sys
from pathlib import Path

path = Path(__file__).parent / "history/input-prefetch/dma.csv"
if len(sys.argv) == 3:
    path = Path(sys.argv[2])
    with sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True) as db:
        # This example has one compute stream, so intersections are disjoint.
        assert db.execute("SELECT count(DISTINCT streamId) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone() == (1,)
        rows = db.execute("""
            SELECT m.streamId, m.copyKind, m.bytes, m.start, m.end,
                   coalesce(sum(min(k.end,m.end)-max(k.start,m.start)),0)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m
            LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k
              ON m.start < k.end AND m.end > k.start
            WHERE m.copyKind=1 AND m.streamId NOT IN
                  (SELECT streamId FROM CUPTI_ACTIVITY_KIND_KERNEL)
            GROUP BY m.streamId, m.start ORDER BY m.start
        """)
        with path.open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow("stream kind bytes start_ns end_ns overlap_ns".split())
            writer.writerows(rows)

with path.open() as f:
    samples = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
assert len(samples) == 576
for size in (4, 16):
    group = [r for r in samples if r["bytes"] == size << 20]
    assert len(group) == 288
    assert all(r["kind"] == 1 and 0 <= r["overlap_ns"] <= r["end_ns"]-r["start_ns"] for r in group)
    total = sum(r["end_ns"]-r["start_ns"] for r in group)
    shared = sum(r["overlap_ns"] for r in group)
    print(f"{size} MiB: {shared/1e6:.3f} of {total/1e6:.3f} ms ({100*shared/total:.2f}%)")
