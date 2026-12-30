"""Validate and summarize the two builds of ClickHouse running Granite."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "history" / "clickhouse-llm-io"
LENGTHS = (53, 128, 512, 1024, 2048, 4096)
VARIANTS = ("before", "after")


def rows(path):
    stream = path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")
    with stream:
        for row in csv.DictReader(stream):
            yield {k: v if k in ("api", "sha256") else int(v) for k, v in row.items()}


def read(directory, trace):
    prefix = "trace-" if trace else ""
    groups = defaultdict(list)
    for call in rows(directory / (prefix + "samples.csv")):
        key = call["length"], call["trial"]
        batch = groups[key]
        if (call["api"] not in ("host", "device") or call["step"] != len(batch)
                or call["elapsed_ns"] <= 0
                or (batch and call["offset_ns"] < batch[-1]["offset_ns"] + batch[-1]["elapsed_ns"])):
            raise ValueError(f"invalid API, time or step at {key}")
        batch.append(call)
    trials = {}
    for sql in rows(directory / (prefix + "sql.csv")):
        key = sql["length"], sql["trial"]
        calls = groups.pop(key)
        count = 4 if key[1] == -1 else (5 if trace else 32)
        if len(calls) != count:
            raise ValueError(f"missing calls at {key}")
        for metric in ("gpu_bytes", "host_bytes"):
            if max(c[metric] for c in calls) != sql[metric]:
                raise ValueError(f"{metric} disagrees with system.query_log at {key}")
        if key[1] != -1:
            trials[key] = sql, calls
    expected = {(n, i) for n in LENGTHS for i in range(1 if trace else 3)}
    if groups or set(trials) != expected:
        raise ValueError("incomplete trial matrix")
    return trials


def traffic(directory):
    calls = {}
    for r in rows(directory / "traffic.csv"):
        key = r["length"], r["step"]
        if key in calls or r["kernels"] <= 0 or min(r["h2d"], r["d2h"], r["d2d"]) < 0:
            raise ValueError(f"invalid CUPTI records at {key}")
        calls[key] = r
    if set(calls) != {(n, i) for n in LENGTHS for i in range(5)}:
        raise ValueError("incomplete CUPTI matrix")
    return calls


def compare(root=ROOT):
    timed, traced = ({v: read(root / v, trace) for v in VARIANTS} for trace in (False, True))
    for pair in (timed, traced):
        for key, (sql, _) in pair["before"].items():
            if sql["sha256"] != pair["after"][key][0]["sha256"]:
                raise ValueError(f"token mismatch at {key}")
    transfers = {v: traffic(root / v) for v in VARIANTS}
    for n in LENGTHS:
        for label in VARIANTS:
            batch = [timed[label][n, i] for i in range(3)]
            calls = [c for _, seq in batch for c in seq]
            pp = median(n * 1e9 / seq[0]["elapsed_ns"] for _, seq in batch)
            tg = median(31e9 / sum(c["elapsed_ns"] for c in seq[1:]) for _, seq in batch)
            yield {
                "tokens": n, "build": label,
                "prefill_tps": round(pp, 2), "decode_tps": round(tg, 2),
                "sql_ms": median(sql["duration_ms"] for sql, _ in batch),
                "device_calls": sum(c["api"] == "device" for c in calls),
                "weights": max(c["weights"] for c in calls),
                "prefill_gpu": max(c["gpu_bytes"] for c in calls if not c["step"]),
                "decode_gpu": max(c["gpu_bytes"] for c in calls if c["step"]),
                "host": max(c["host_bytes"] for c in calls),
                **{f"{phase}_{direction}": transfers[label][n, step][direction]
                   for phase, step in (("prefill", 0), ("first_decode", 1))
                   for direction in ("h2d", "d2h", "d2d")},
            }


if __name__ == "__main__":
    report = list(compare(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT))
    output = csv.DictWriter(sys.stdout, fieldnames=report[0], lineterminator="\n")
    output.writeheader()
    output.writerows(report)
