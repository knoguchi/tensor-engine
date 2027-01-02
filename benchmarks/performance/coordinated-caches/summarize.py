"""Summarize fixed trace runs and retain per-model latency and service fairness."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

BLOCK = 128 << 10
CASE = ("models", "clients", "budget_mib")
ROOT = Path(__file__).parent
source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "trials.csv"

runs = defaultdict(list)
with source.open() as f:
    for row in csv.DictReader(f):
        runs[tuple(int(row[k]) for k in CASE) + (row["policy"], int(row["round"]))].append(row)

summary = defaultdict(list)
per_model = defaultdict(list)
for (*case, policy, round_no), rows in runs.items():
    assert len(rows) == case[0]
    assert {int(r["model"]) for r in rows} == set(range(case[0]))
    hits, joined, reads, unique = (
        sum(int(r[k]) for r in rows) for k in ("hits", "coalesced", "reads", "unique_reads")
    )
    total = hits + joined + reads
    rates = [int(r["queries"]) / int(r["request_ns"]) for r in rows]
    fairness = sum(rates) ** 2 / (len(rates) * sum(r * r for r in rates))
    summary[(*case, policy)].append((
        100 * (hits + joined) / total,
        reads * BLOCK / (1 << 20),
        (reads - unique) * BLOCK / (1 << 20),
        fairness,
        max(int(r["p95_ns"]) for r in rows) / 1e6,
        joined,
    ))
    for row in rows:
        hits, joined, reads = (int(row[k]) for k in ("hits", "coalesced", "reads"))
        per_model[(*case, policy, int(row["model"]))].append((
            100 * (hits + joined) / (hits + joined + reads),
            int(row["p95_ns"]) / 1e6,
            reads * BLOCK / (1 << 20),
        ))

out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow((*CASE, "policy", "hit_pct", "file_mib", "reread_mib", "jain_service",
              "worst_model_p95_ms", "joined"))
for case, values in sorted(summary.items()):
    assert len(values) == 4
    out.writerow([*case, *(f"{median(v):.6f}" for v in zip(*values))])

path = source.with_name("model-summary.csv")
with path.open("w") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow((*CASE, "policy", "model", "hit_pct", "p95_ms", "file_mib"))
    for key, rows in sorted(per_model.items()):
        assert len(rows) == 4
        out.writerow([*key, *(f"{median(v):.6f}" for v in zip(*rows))])
