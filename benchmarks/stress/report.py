"""Normalize native benchmark output. Keep diagnostic traces out of timings."""

import argparse
import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, fields, rows):
    with path.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)


def qwen(lines):
    if not lines or len(lines) % 17:
        raise ValueError("incomplete Qwen4 continuation")
    for i in range(0, len(lines), 17):
        block = [tuple(map(int, s.split())) for s in lines[i : i + 17]]
        yield (
            i // 17,
            block[0][0],
            sum(t for t, _ in block[1:]),
            " ".join(str(v) for _, v in block),
        )


def traces(directory, stages_only=False):
    for path in sorted(directory.glob("*-trace.log")):
        if stages_only and not path.stem.endswith("-stages-trace"):
            continue
        data = defaultdict(list)
        for line in path.read_text().splitlines():
            if line.startswith("interval,"):
                _, kind, a, b, size = line.split(",")
                data[kind].append((int(b) - int(a), int(size)))
        for k, values in sorted(data.items()):
            yield (
                path.stem,
                k,
                len(values),
                sum(x for x, _ in values),
                sum(x for _, x in values),
            )
    for path in sorted(directory.glob("*-trace.sqlite")):
        if stages_only and not path.stem.endswith("-stages-trace"):
            continue
        with sqlite3.connect(path) as db:
            for table in ("KERNEL", "MEMCPY", "RUNTIME"):
                key = {
                    "KERNEL": "shortName",
                    "MEMCPY": "copyKind",
                    "RUNTIME": "nameId",
                }[table]
                source = "CUPTI_ACTIVITY_KIND_" + table
                if table == "MEMCPY":
                    query = f"SELECT {key},count(*),sum(end-start),sum(bytes) FROM {source} GROUP BY 1"
                else:
                    query = f"SELECT value,count(*),sum(end-start),0 FROM {source} JOIN StringIds ON {key}=id GROUP BY 1"
                for name, n, ns, size in db.execute(query + " ORDER BY 1"):
                    yield path.stem, table + "/" + str(name), n, ns, size


def report(directory, sim, out, saved=None, stages_only=False):
    out.mkdir(parents=True, exist_ok=True)
    times = defaultdict(list)
    predictions = {}
    metrics = []

    def add(device, case, size, phase, run, ns, units=1):
        if ns <= 0:
            raise ValueError("invalid duration")
        times[device, case, size, phase, units].append((run, ns))

    def llm(device, case, n, run, pp, tg, ids):
        count = 16 if case == "qwen" else 128
        key = device, case, n
        if len(ids.split()) != count + 1 or predictions.setdefault(key, ids) != ids:
            raise ValueError(f"missing or unstable predictions for {key}")
        add(device, case, n, "prefill", run, int(pp), n)
        add(device, case, n, "decode", run, int(tg), count)

    if saved:
        for r in read(saved):
            if r["variant"] == "new":
                run = int(r["run"]) - 1
                llm(
                    "black-cuda",
                    "qwen",
                    int(r["prompt"]),
                    run,
                    r["prefill_ns"],
                    r["decode_16_ns"],
                    r["predicted_ids"],
                )
    for path in sorted(directory.glob("*.out")):
        if path.stem.endswith("-trace") or path.stem.endswith("-sim"):
            continue
        host, backend, case, *length = path.stem.split("-")
        device = host + "-" + backend
        if case == "stages":
            for r in read(path):
                add(device, "stage", 1, r["stage"], int(r["run"]), int(r["ns"]))
            continue
        if stages_only:
            continue
        if case not in ("granite", "qwen"):
            raise ValueError(path)
        if saved and device == "black-cuda" and case == "qwen":
            raise ValueError("choose either fresh or saved CUDA Qwen4 timings")
        n = int(length[0])
        lines = path.read_text().splitlines()
        expected_rows = 3 if backend == "cpu" else 6
        if len(lines) != expected_rows * (17 if case == "qwen" else 1):
            raise ValueError(f"incomplete trials in {path}")
        if case == "qwen":
            for row in qwen(lines):
                llm(device, case, n, *row)
        else:
            for line in lines:
                run, pp, tg, ids = line.split(",")
                llm(device, case, n, int(run), pp, tg, ids)
        counters = dict(
            re.findall(r"(\w+)(?:: |=)(\d+)", path.with_suffix(".log").read_text())
        )
        for k, v in sorted(counters.items()):
            metrics.append([device, case, n, k, v])
    # Reject partial stage runs instead of reporting a biased median.
    for device, case, size, phase, units in list(times):
        if case == "stage":
            for stage in ("wind_step", "rk1", "rk2", "rk3", "physics"):
                trials = times.get((device, case, size, stage, units), [])
                if [i for i, _ in trials] != list(range(9)):
                    raise ValueError(f"incomplete {device} {stage}")
    if stages_only and not times:
        raise ValueError("missing stage probes")
    for r in [] if stages_only else read(sim / "times.csv"):
        steps = 256 if r["case"] == "wind" else 1200
        add(
            r["backend"],
            r["case"],
            steps,
            "trajectory",
            int(r["trial"]),
            round(float(r["ms"]) * 1e6),
            steps,
        )
        for k in ("host_bytes", "device_bytes"):
            metrics.append([r["backend"], r["case"], steps, k, int(r[k])])
    for r in [] if stages_only else read(sim / "errors.csv"):
        if not 0 <= float(r["max_abs"]) <= float(r["atol"]):
            raise ValueError(f"invalid checkpoint {r}")
    summary = []
    trials = []
    for key, values in sorted(times.items()):
        warm = [ns for run, ns in values if run > 0]
        if not warm:
            raise ValueError(f"no timed samples for {key}")
        ns = median(warm)
        summary.append(
            [*key, len(warm), ns, min(warm), max(warm), round(key[-1] * 1e9 / ns, 3)]
        )
        trials.extend([*key, run, t] for run, t in values)
    pred = []
    for (device, case, n), ids in sorted(predictions.items()):
        ref = "mac-cpu" if n != 4096 else "black-direct"
        expected = predictions[ref, case, n]
        diff = [
            str(i)
            for i, (a, b) in enumerate(zip(ids.split(), expected.split()))
            if a != b
        ]
        pred.append([device, case, n, ref, " ".join(diff), ids])
    key = "device case size phase units"
    write(
        out / "timings.csv", key + " samples median_ns min_ns max_ns units_s", summary
    )
    write(out / "trials.csv", key + " run ns", trials)
    write(
        out / "predictions.csv",
        "device case prompt reference mismatch_positions ids",
        pred,
    )
    write(
        out / "counters.csv",
        "device case size counter value",
        sorted(set(map(tuple, metrics))),
    )
    write(
        out / "profile.csv",
        "trace event count total_ns bytes",
        traces(directory, stages_only),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("target/stress"))
    parser.add_argument("--sim", type=Path, default=Path("target/simulations"))
    parser.add_argument("--out", type=Path, default=Path("target/stress/report"))
    parser.add_argument("--saved-qwen", type=Path)
    parser.add_argument("--stages-only", action="store_true")
    a = parser.parse_args()
    if a.stages_only and a.saved_qwen:
        parser.error("stage reports exclude saved model runs")
    report(a.raw, a.sim, a.out, a.saved_qwen, a.stages_only)
