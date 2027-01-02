"""Check the archived release candidate against the accepted #263 results."""
import csv
from pathlib import Path

candidate = Path(__file__).resolve().parent
baseline = candidate.parent


def table(path, fields):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[field] for field in fields): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"{path.name}: duplicate rows")
    return result


def compare(path, keys, columns):
    old, new = (table(root / path, keys.split()) for root in (baseline, candidate))
    if old.keys() != new.keys():
        raise ValueError(f"{path}: changed coverage")
    changed = [
        key for key in old
        if any(old[key][field] != new[key][field] for field in columns.split())
    ]
    print(f"{path}: {len(new)} rows, {len(changed)} changed")
    if changed:
        raise ValueError(f"{path}: first changed row {changed[0]}")


for schedule in ("short", "long"):
    fields = "left right field step"
    compare(f"{schedule}/errors.csv", fields, "max_abs atol")
    compare(f"{schedule}/failed-checkpoints.csv", fields, "max_abs atol")
    compare(f"{schedule}/predictions.csv", "device case prompt", "ids mismatch_positions")

compare("long/drift.csv", "backend step", "mass_relative water_relative")
compare("long/placement.csv", "backend stage", "calls cpu_per_call gpu_per_call of_gpu_fused")
