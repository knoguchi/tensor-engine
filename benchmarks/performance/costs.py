"""Export shape-keyed CPU/CUDA placement costs from wall and Nsight samples."""

import argparse
import csv
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

ROOT = Path(__file__).resolve().parent / "history/costs-pr81"
KEY = ("op", "rows", "k", "n")
WALL = ("cpu", "idle_sync", "x_upload", "rhs_upload", "submit", "finish", "download",
        "total", "cached_weight")
TRACE = ("kernel", "x_dma", "rhs_dma", "out_dma", "cached_kernel")
SIZES = ("x_bytes", "rhs_bytes", "out_bytes")


def cases():
    for rows in (1, 8, 64, 256, 1024, 4096):
        for k in (64, 512, 2048):
            for op in ("add", "mul", "exp", "sum", "softmax"):
                yield op, rows, k, 1 if op == "sum" else k
        for k, n in ((64, 64), (512, 512), (512, 2048), (2048, 512)):
            yield "matmul", rows, k, n


def sizes(key):
    op, rows, k, n = key
    rhs = k*n if op == "matmul" else rows*k if op in ("add", "mul") else 0
    return rows*k*4, rhs*4, rows*n*4


def extract(db_path, target, samples):
    """Match ordered device activities to the benchmark's serial transfer protocol."""
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        events = iter(db.execute("""
            SELECT start, end, copyKind, bytes, '' FROM CUPTI_ACTIVITY_KIND_MEMCPY
              WHERE copyKind IN (1,2)
            UNION ALL
            SELECT k.start, k.end, 0, 0, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
              JOIN StringIds s ON s.id=k.shortName
            ORDER BY 1
        """).fetchall())

    def event(kind, size=0):
        record = next(events, None)
        if not record or record[2:4] != (kind, size) or record[1] <= record[0]:
            raise ValueError(f"expected activity {(kind, size)}, found {record}")
        return record[1]-record[0], record[4]

    rows = []
    for key in cases():
        x, rhs, out = sizes(key)
        product = key[0] == "matmul"
        if product:
            event(1, rhs)  # bind the persistent weight once
        for i in range(-3, samples):
            up = event(1, x)[0]
            weight = event(1, rhs)[0] if rhs else 0
            kernel, symbol = event(0)
            down = event(2, out)[0]
            cached = 0
            if product:
                event(1, x)
                cached, _ = event(0)
                event(2, out)
            if i >= 0:
                rows.append((*key, i, symbol, kernel, up, weight, down, cached))
    if next(events, None):
        raise ValueError("unexpected trailing activities")
    with target.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow((*KEY, "sample", "symbol", *(s+"_ns" for s in TRACE)))
        writer.writerows(rows)


def load(path, count, fields):
    with path.open() as f:
        data = list(csv.DictReader(f))
    groups = {}
    for row in data:
        key = (row["op"], *(int(row[k]) for k in KEY[1:]))
        group = groups.setdefault(key, [])
        if int(row["sample"]) != len(group):
            raise ValueError(f"bad sample order for {key}")
        values = {k: int(row[k+"_ns"]) for k in fields}
        for k, v in values.items():
            missing = ((k.startswith("rhs_") and not sizes(key)[1])
                       or (k.startswith("cached_") and key[0] != "matmul"))
            if (missing and v != 0) or (not missing and v <= 0):
                raise ValueError(f"invalid {k} for {key}")
        if fields == WALL:
            if tuple(int(row[k]) for k in SIZES) != sizes(key):
                raise ValueError("wrong transfer sizes")
            values["resident"] = values["submit"] + values["finish"]
            if sum(values[k] for k in ("x_upload", "rhs_upload", "resident", "download")) > values["total"]:
                raise ValueError("overlapping wall phases")
            error = float(row["max_abs_error"])
            if not math.isfinite(error) or error < 0:
                raise ValueError("invalid error")
            values["error"] = error
            values["implementation"] = row["kernel"]
        else:
            values["symbol"] = row["symbol"]
        group.append(values)
    if set(groups) != set(cases()) or any(len(g) != count for g in groups.values()):
        raise ValueError("incomplete cost matrix")
    return groups


def stats(values):
    values = sorted(values)
    return {"p50": median(values), "p95": values[math.ceil(.95*len(values))-1]}


def export(root):
    metadata = json.loads((root/"metadata.json").read_text())
    wall = load(root/"samples.csv", metadata["wall_samples"], WALL)
    trace = load(root/"trace.csv", metadata["trace_samples"], TRACE)
    records = []
    for key in cases():
        w, t = wall[key], trace[key]
        record = dict(zip(KEY, key, strict=True))
        record.update(zip(SIZES, sizes(key), strict=True))
        implementations = {r["implementation"] for r in w}
        if len(implementations) != 1:
            raise ValueError(f"implementation changed for {key}")
        record["implementation"] = implementations.pop()
        record["symbols"] = sorted({r["symbol"] for r in t})
        record["max_abs_error"] = max(r["error"] for r in w)
        for name, group, fields in (("wall_ns", w, WALL+("resident",)), ("device_ns", t, TRACE)):
            record[name] = {k: stats(r[k] for r in group) for k in fields if group[0][k]}
        records.append(record)
    return {"schema": 1, "metadata": metadata, "costs": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--sqlite", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.sqlite:
        meta = json.loads((args.directory/"metadata.json").read_text())
        extract(args.sqlite, args.directory/"trace.csv", meta["trace_samples"])
    result = export(args.directory)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+"\n")
    else:
        print(json.dumps(result, indent=2))
