"""Compare persistent CUDA buffer planning with saved #78 runs."""

import argparse
import csv
from pathlib import Path
import sqlite3

from graph_pipeline import HISTORY, read
from graph_storage import compare as compare_storage

BASE = HISTORY / "graph-pr78/reuse"
CURRENT = HISTORY / "graph-pr79/planned"


def allocations(db_path, dest):
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        events = db.execute("""
            SELECT r.start, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId=s.id
            WHERE s.value IN ('cuMemAllocAsync','cuGraphLaunch')
               OR s.value LIKE 'cuStreamBeginCapture%'
            ORDER BY r.start
        """).fetchall()
    starts = [t for t, name in events if name.startswith("cuStreamBeginCapture")]
    launches = [t for t, name in events if name == "cuGraphLaunch"]
    calls = [t for t, name in events if name == "cuMemAllocAsync"]
    with dest.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("captures", "allocations", "after_first_capture_start", "during_replay"))
        writer.writerow((len(starts), len(calls), sum(t >= starts[0] for t in calls),
                         sum(t >= launches[0] for t in calls)))


def init_ms(folder):
    values = {int(row["init_ns"]) for row in read(folder / "pipeline.csv")}
    if len(values) != 1:
        raise ValueError("expected one constructor per run")
    return values.pop() / 1e6


def compare(root=CURRENT, traces=None):
    for order, budget, old, new in compare_storage(root, traces, BASE):
        path = Path(order) / str(budget)
        dest = root / path / "allocations.csv"
        if traces:
            allocations(traces / path / "pipeline.sqlite", dest)
        record, = read(dest)
        if (int(record["captures"]) != new[2] or not int(record["allocations"])
                or int(record["after_first_capture_start"]) or int(record["during_replay"])):
            raise ValueError(f"unexpected allocation or capture in {path}")
        yield order, budget, init_ms(BASE / path), init_ms(root / path), old, new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=CURRENT)
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    print("| Order | Budget B | Init #78 ms | Init #79 ms | Warm #78 ms | Warm #79 ms | Change | Live MiB | Graphs |")
    print("| --- |" + " ---: |" * 8)
    for order, budget, a, b, old, new in compare(args.directory, args.traces):
        print(f"| {order} | {budget} | {a:.3f} | {b:.3f} | {old[0]:.3f} | {new[0]:.3f} | "
              f"{new[0]/old[0]-1:+.1%} | {new[6]:.2f} | {new[2]} |")
