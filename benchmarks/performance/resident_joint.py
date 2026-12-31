"""Validate the oracle and compare within the same graph, shape and budget."""
from collections import defaultdict
import csv
import gzip
from pathlib import Path
from statistics import median

DATA = Path(__file__).parent / "history" / "resident-joint" / "black.csv.gz"
METRICS = ("plan_ns", "execute_ns", "matched", "upload", "download", "peak",
           "evictions", "reload")


def load(path):
    records = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream):
            case = tuple(row[k] for k in ("graph", "rows", "k", "n", "budget"))
            assert int(row["peak"]) <= int(row["budget"])
            assert (int(row["matched"]) > 0) == (row["state"] == "resident")
            records[case, row["state"], row["mode"]].append(row)
    with gzip.open(path.with_name("reuse.csv.gz"), "rt") as stream:
        for row in csv.DictReader(stream):
            case = tuple(row[k] for k in ("graph", "rows", "k", "n", "budget"))
            assert int(row["peak"]) <= int(row["budget"])
            if int(row["trial"]) >= 3:
                records[case, "reuse", row["mode"]].append(row)
    cases = sorted({key[0] for key in records})
    assert len(cases) == 54
    result = {}
    for case in cases:
        for state in ("cold", "resident", "evicted", "reuse"):
            if state != "reuse":
                oracle, = records[case, state, "oracle"]
            for mode in ("keyed", "regions", "joint") if state in ("cold", "reuse") else ("keyed", "regions"):
                trials = records[case, state, mode]
                assert sorted(int(t["trial"]) for t in trials) == (list(range(3, 12)) if state == "reuse" else list(range(1, 10)))
                if mode == "keyed" and state != "reuse":
                    for t in trials:
                        assert t["complete"] == "true"
                        assert t["estimated_ns"] == oracle["estimated_ns"]
                values = {k: median(int(t[k]) for t in trials) for k in METRICS}
                values["total"] = median(int(t["plan_ns"]) + int(t["execute_ns"])
                                         for t in trials)
                values["layout"] = tuple(trials[0][k] for k in ("cpu", "gpu", "fused"))
                result[case, state, mode] = values
    return cases, result


def main():
    cases, data = load(DATA)
    print("state,mode,plan_ns,execute_ns,matched,upload,download,peak,evictions,reload,"
          "sum_transfer,execution_change_pct,total_change_pct,wins,worst_pct")
    for state in ("cold", "resident", "evicted", "reuse"):
        new = [data[c, state, "keyed"] for c in cases]
        for mode in ("regions", "joint", "keyed") if state in ("cold", "reuse") else ("regions", "keyed"):
            base = [data[c, state, mode] for c in cases]
            def changes(metric):
                return [100 * (a[metric] / b[metric] - 1) for a, b in zip(new, base)]
            diffs = changes("execute_ns")
            print(state, mode, *(median(r[k] for r in base) for k in METRICS),
                  sum(r["upload"] + r["download"] for r in base),
                  round(median(diffs), 2), round(median(changes("total")), 2),
                  sum(x < 0 for x in diffs), round(max(diffs), 2), sep=",")


if __name__ == "__main__":
    main()
