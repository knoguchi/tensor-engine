"""Compare saved placement costs and memory pressure on branched graphs."""

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from placement import HISTORY
from placement_report import compare as saved

ROOT = HISTORY / "placement-pressure"
BUDGETS = (1, 2, 4, 6, 8, 16, 24, 32, 128)
METRICS = ("elapsed_ns", "h2d_bytes", "d2h_bytes", "gpu_ops", "peak_bytes",
           "evictions", "spill_bytes", "reload_bytes")
MIB = 1 << 20


def read(folder, suite, budget, trials):
    groups = defaultdict(list)
    with gzip.open(folder / f"{suite}-{budget}.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            key = row["op"], int(row["rows"]), int(row["k"]), int(row["n"])
            group = groups[key]
            if row["mode"] != "cost" or int(row["sample"]) != len(group):
                raise ValueError("unexpected policy or trial")
            values = tuple(int(row[k]) for k in METRICS)
            ns, up, down, ops, peak, evictions, spill, reload = values
            error = float(row["max_abs_error"])
            if not math.isfinite(error) or not 0 <= error <= 1e-4:
                raise ValueError("output mismatch")
            if (ns <= 0 or min(values) < 0 or peak > budget*MIB or ops > int(row["stages"])
                    or spill > down or reload > up or (not evictions and (spill or reload))):
                raise ValueError(f"invalid resource counts for {key}")
            group.append(values)
    result = {}
    for key, group in groups.items():
        if len(group) != trials or len({r[1:] for r in group}) != 1:
            raise ValueError(f"unstable or incomplete resource counts for {key}")
        result[key] = (median(r[0] for r in group), *group[0][1:])
    return result


def compare(root=ROOT):
    previous = {(b, key): data["cost"] for b, key, data in saved()}
    for suite, budgets in (("common", (16, 128)), ("fork", BUDGETS)):
        for budget in budgets:
            old = read(root/"baseline", suite, budget, 1 if suite == "common" else 11)
            new = read(root/"current", suite, budget, 11)
            if suite == "common":
                expected = {key for b, key in previous if b == budget}
            else:
                expected = {(op, rows, 512, 512) for op in ("fork_mul", "fork_exp")
                            for rows in (256, 1024, 4096)}
            if old.keys() != expected or new.keys() != expected:
                raise ValueError("incomplete pressure matrix")
            for key, baseline in old.items():
                if suite == "common":
                    # Supplement the archived timing with the missing memory counters.
                    control = previous[budget, key]
                    if baseline[1:4] != control[1:]:
                        raise ValueError(f"instrumented policy diverged from #82 at {key}")
                    baseline = (*control, *baseline[4:])
                yield suite, budget, key, baseline, new[key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args()
    print("suite,budget_mib,op,rows,k,n,policy", *METRICS, sep=",")
    for suite, budget, key, old, new in compare(args.directory):
        for policy, values in (("82", old), ("pressure", new)):
            print(suite, budget, *key, policy, *values, sep=",")
