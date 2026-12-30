"""Compare the 64-row 512x128 join and all warm shapes with #115 and #117."""
import csv
import gzip
import json
import sqlite3
import sys
from pathlib import Path
from statistics import median

from regions import extract, read
from short_graph import comparison, history, probe, summary, timings


def collect(folder):
    extract(folder)
    for name in ("before", "after"):
        probe(folder, name, launches=8, size=131072, output_size=32768)
    with gzip.open(folder / "softmax.csv.gz", "wt") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["version", "trial", "elapsed_ns", "left_ns", "right_ns"])
        for version in ("before", "drain/after", "sixteen/after", "after"):
            wall = timings(folder / (version + ".csv"))
            path = folder / (version + ".sqlite")
            with sqlite3.connect(path.as_uri()+"?mode=ro", uri=True) as db:
                durations = db.execute("""
                    SELECT end-start FROM CUPTI_ACTIVITY_KIND_KERNEL k
                    JOIN StringIds s ON s.id=k.shortName WHERE value='warp_softmax'
                    ORDER BY start
                """).fetchall()
            assert len(durations) == 2048
            for i in range(24, 1024):
                writer.writerow([version, i, wall[i], durations[2*i][0], durations[2*i+1][0]])
    with gzip.open(folder / "controls.csv.gz", "wt") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mode", "trial", "elapsed_ns"])
        for mode in range(6):
            values = timings(folder / f"mode{mode}.csv")
            for trial in range(24, 1024):
                writer.writerow([mode, trial, values[trial]])
    with gzip.open(folder / "phases.csv.gz", "wt") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("run trial elapsed_ns alloc_upload_ns upload_wait_ns "
                         "dtoh_api_ns read_wait_ns").split())
        for run in range(3):
            values = timings(folder / f"t{run}.csv")
            phases = (folder / f"p{run}").read_text().splitlines()
            assert len(phases) == len(values)
            for trial in range(24, 1024):
                metrics = json.loads(phases[trial])
                assert len(metrics) == 4
                writer.writerow([run, trial, values[trial], *metrics])


def report(folder):
    changes = comparison(folder, "fork-graph", 118, "medium-graph", 115)
    eligible = [b for (_, _, n, m, rows, _), (_, b) in changes.items()
                if any(16384 < rows * width * 4 < 65536 for width in (n, m))]
    print("Eligible", len(eligible), sum(x > 0 for x in eligible),
          median(eligible), min(eligible), file=sys.stderr)
    for name in ("before", "after"):
        rows = list(read(folder, name+"_profile"))
        assert len(rows) == 1000
        summary(name, rows, 67)
    kernels = list(read(folder, "softmax"))
    for version in ("before", "drain/after", "sixteen/after", "after"):
        rows = [r for r in kernels if r["version"] == version]
        assert len(rows) == 1000
        summary(version, rows, 67)
    controls = list(read(folder, "controls"))
    for mode in "012345":
        rows = [r for r in controls if r["mode"] == mode]
        assert len(rows) == 1000
        summary(mode, rows, 67)
    phases = list(read(folder, "phases"))
    for run in "012":
        rows = [r for r in phases if r["run"] == run]
        assert len(rows) == 1000
        for slow in (False, True):
            subset = [r for r in rows if (int(r["elapsed_ns"]) >= 67000) == slow]
            if subset:
                summary((run, "slow" if slow else "fast"), subset, 67)


if __name__ == "__main__":
    directory = history / "wide-join"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        collect(directory)
    report(directory)
