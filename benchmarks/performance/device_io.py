"""Collect device graph timings and CUDA D2D traffic from Nsight Systems."""
import argparse
import csv
import re
import sqlite3
import sys
from pathlib import Path
from statistics import median

HISTORY = Path(__file__).parent / "history" / "device-io-pr87"
CASES = [(op, rows) for op in ("add", "softmax") for rows in (1, 128, 1024, 4096)]


def collect(directory):
    log = (directory / "timing.log").read_text()
    assert "test result: ok." in log
    trials = re.findall(r"IO,(\w+),(\d+),(\d+),(\d+)", log)
    if len(trials) != 31 * len(CASES):
        raise ValueError("incomplete timing log")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["op", "rows", "kernels", "d2d_calls", "d2d_bytes",
                     *(f"ns_{i}" for i in range(31))])
    for i, (op, rows) in enumerate(CASES):
        path = directory / f"trace.{i+1}.sqlite"
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            kernels, = db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
            if kernels != (1 if op == "add" else 2):
                raise ValueError(f"unexpected kernels in {path}")
            calls = size = 0
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMCPY'").fetchone():
                calls, size = db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(bytes),0) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=8"
                ).fetchone()
        samples = []
        for name, n, trial, value in trials[i*31:(i+1)*31]:
            if (name, int(n), int(trial)) != (op, rows, len(samples)):
                raise ValueError("unexpected timing order")
            samples.append(int(value))
        writer.writerow([op, rows, kernels, calls, size, *samples])


def read(path):
    with path.open() as f:
        result = {}
        for row in list(csv.reader(f))[1:]:
            n, kernels, calls, size, *samples = map(int, row[1:])
            if len(samples) != 31 or min(samples) <= 0 or kernels < 1:
                raise ValueError("invalid measurement")
            result[row[0], n] = median(samples)/1000, calls, size
        if list(result) != CASES:
            raise ValueError("incomplete measurements")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    else:
        before, after = (read(HISTORY / f"{name}.csv") for name in ("before", "after"))
        print("op,rows,before_us,after_us,change_pct,before_calls,after_calls,before_bytes,after_bytes")
        for op, rows in CASES:
            a, ac, ab = before[op, rows]
            b, bc, bb = after[op, rows]
            print(op, rows, a, b, round(100*(b/a-1), 2), ac, bc, ab, bb, sep=",")
