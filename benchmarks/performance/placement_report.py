"""Compare cost-aware and capacity-only placement with both device controls."""

import argparse
import csv
from pathlib import Path
import gzip
import math
from collections import defaultdict
from statistics import median

from placement import HISTORY, calibration

ROOT = HISTORY / "placement-pr82"
MODES = ("cpu", "gpu", "legacy", "cost")


def samples(path, modes):
    groups = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for row in csv.DictReader(f):
            key = row["op"], int(row["rows"]), int(row["k"]), int(row["n"])
            mode = row["mode"]
            group = groups[key, mode]
            if int(row["sample"]) != len(group):
                raise ValueError("invalid sample sequence")
            ns, up, down, ops, stages = [int(row[k]) for k in (
                "elapsed_ns", "h2d_bytes", "d2h_bytes", "gpu_ops", "stages")]
            error = float(row["max_abs_error"])
            if ns <= 0 or not math.isfinite(error) or not 0 <= error <= 1e-4:
                raise ValueError("invalid timing or output")
            if not 0 <= ops <= stages or min(up, down) < 0:
                raise ValueError("invalid placement")
            if mode == "cpu" and (ops or up or down):
                raise ValueError("CPU control used CUDA")
            if mode == "gpu" and ops != stages:
                raise ValueError("GPU control fell back")
            group.append((ns, up, down, ops))
    cases = {line[:4] for line in calibration() if len(line) == 6}
    for op, rows, k, n in list(cases):
        if (op, k, n) == ("matmul", 512, 512):
            cases.update((name, rows, k, n) for name in ("matmul_warm", "matmul_chain", "add_softmax"))
    if set(groups) != {(key, mode) for key in cases for mode in modes}:
        raise ValueError("incomplete placement matrix")
    result = {}
    for case, group in groups.items():
        if len(group) != 11 or len({r[1:] for r in group}) != 1:
            raise ValueError("missing trials or unstable placement")
        result[case] = (median(r[0] for r in group), *group[0][1:])
    return result


def compare(root=ROOT):
    first = samples(root/"samples.csv.gz", MODES)
    second = samples(root/"ample.csv.gz", MODES[2:])
    for budget, table in ((16, first), (128, second)):
        for key, mode in first:
            if mode == "cpu":
                yield budget, key, {m: (first if m in MODES[:2] else table)[key, m] for m in MODES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args()
    print("budget_mib,op,rows,k,n,mode,median_ns,h2d_bytes,d2h_bytes,gpu_ops")
    for budget, key, data in compare(args.directory):
        for name, values in data.items():
            print(budget, *key, name, *values, sep=",")
