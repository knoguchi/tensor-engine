"""Extract Nsight copy intervals for the 512-row fork and replay #117."""
import csv
import gzip
import sqlite3
import sys
from pathlib import Path
from statistics import median

from regions import extract, read
from short_graph import comparison, history


def elapsed(path):
    with path.open() as f:
        return [int(line.split(",")[9]) for line in f
                if line.startswith("fork,128,512,64,512,1,")]


def profile(folder, name, writer):
    full = name.startswith("full")
    traced = elapsed(folder / (name + ".log"))
    wall = [] if full else elapsed(folder / (name + ".csv"))
    with sqlite3.connect((folder / (name + ".sqlite")).as_uri()+"?mode=ro", uri=True) as db:
        copies = db.execute("""
            SELECT m.start,m.end,m.copyKind,m.bytes,r.start,r.end
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            USING(correlationId) ORDER BY m.start
        """).fetchall()
        # Cold calls interleave five weight uploads. Match only warm triples.
        starts = [i for i in range(len(copies)-2)
                  if [v[2:4] for v in copies[i:i+3]] ==
                  [(1, 262144), (2, 1048576), (2, 131072)]]
        if full:
            assert len(starts) == 24 and len(traced) == 21
            calls = zip(range(1, 22), starts[3:], traced, [""]*21)
        else:
            assert len(starts) == 1023 and len(traced) == len(wall) == 1024
            calls = zip(range(24, 1024), starts[23:], traced[24:], wall[24:])
        for trial, i, duration, untraced in calls:
            h, d, e = copies[i:i+3]
            kernels = db.execute("""
                SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
                WHERE start BETWEEN ? AND ? ORDER BY start
            """, (h[1], d[0])).fetchall()
            assert len(kernels) == 4 and kernels[-1][1] <= d[0]
            # The API can return before pinned DMA finishes. Keep the signed delta.
            writer.writerow([name, trial, untraced, duration, h[1]-h[0],
                             sum(b-a for a, b in kernels), kernels[-1][1]-kernels[0][0],
                             d[1]-d[0], d[5]-d[4], d[5]-d[1], e[0]-d[1], e[1]-e[0]])


def collect(folder):
    extract(folder)
    with gzip.open(folder / "profiles.csv.gz", "wt") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("run trial elapsed_ns traced_ns h2d_ns kernels_ns span_ns "
                         "first_ns first_api_ns return_delta_ns gap_ns second_ns").split())
        for name in ("full1", "full2", "full3", "before", "after"):
            profile(folder, name, writer)


def report(folder):
    changes = comparison(folder, "medium-graph", 117, "short-graph", 114, 115)
    eligible = [b for (_, _, n, m, rows, _), (_, b) in changes.items()
                if any(65536 <= rows * width * 4 <= 1048576 for width in (n, m))]
    print("Eligible", len(eligible), sum(x > 0 for x in eligible),
          median(eligible), min(eligible), file=sys.stderr)
    records = list(read(folder, "profiles"))
    for name in ("full1", "full2", "full3", "before", "after"):
        rows = [r for r in records if r["run"] == name]
        assert len(rows) == (21 if name.startswith("full") else 1000)
        print(name, {k: median(int(r[k]) for r in rows)
                     for k in rows[0] if k.endswith("_ns") and rows[0][k]}, file=sys.stderr)


if __name__ == "__main__":
    directory = history / "fork-graph"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        collect(directory)
    report(directory)
