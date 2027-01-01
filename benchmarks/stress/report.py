"""Normalize native benchmark output. Keep diagnostic traces out of timings."""

import argparse
import csv
import math
import re
import sqlite3
from collections import defaultdict
from itertools import combinations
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


BACKENDS = ("mac-cpu", "mac-metal", "black-cpu", "black-cuda")
# Freeze the release thresholds from examples/weather/compare.py so a
# changed tolerance in a raw CSV cannot hide a regression.
ATOL = {
    "rho": 5e-5,
    "theta": 0.01,
    "vapor": 1e-5,
    "cloud": 1e-5,
    "rain": 1e-6,
    "u": 0.02,
    "v": 0.02,
    "w": 0.02,
    "pi": 1e-5,
    "total": 1e-5,
}


def require_complete(label, actual, expected):
    actual = list(actual)
    missing = expected - set(actual)
    extra = set(actual) - expected
    if missing or extra or len(actual) != len(expected):
        raise ValueError(
            f"incomplete or mixed {label}: {len(actual)} rows for {len(expected)} keys, "
            f"missing {sorted(missing)[:2]}, unexpected {sorted(extra)[:2]}"
        )


def validate_release(predictions, rows, errors, drift, schedule):
    models = {(d, "qwen", n) for d in BACKENDS for n in (32, 128)}
    models.update(
        (d, "granite", n)
        for d in (*BACKENDS, "black-direct")
        for n in (128, 4096)
        if n == 128 or not d.endswith("-cpu")
    )
    require_complete("model runs", predictions, models)
    require_complete(
        "simulation runs",
        ((r["backend"], r["case"], int(r["trial"])) for r in rows),
        {
            (d, case, i)
            for d in BACKENDS
            for case, (_, _, count) in schedule.items()
            for i in range(1, count + 1)
        },
    )
    steps, interval, _ = schedule["wind"]
    weather = range(600, schedule["weather"][0] + 1, 600)
    checkpoints = {("wind", i, 1e-5) for i in range(interval, steps + 1, interval)}
    checkpoints.update((field, i, tol) for field, tol in ATOL.items() for i in weather)
    require_complete(
        "checkpoints",
        (
            (r["left"], r["right"], r["field"], int(r["step"]), float(r["atol"]))
            for r in errors
        ),
        {
            (a, b, *checkpoint)
            for a, b in combinations(BACKENDS, 2)
            for checkpoint in checkpoints
        },
    )
    if drift is not None:
        require_complete(
            "conservation checks",
            ((r["backend"], int(r["step"])) for r in drift),
            {(d, i) for d in BACKENDS for i in weather},
        )


def report(
    directory, sim, out, saved=None, stages_only=False, *, long_run=False, release=False
):
    if release and (stages_only or saved):
        raise ValueError("release reports require fresh runs of all four workloads")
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
        if path.stem.endswith(("-trace", "-sim", "-sim-long")):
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
        if release and path.stem != f"{device}-{case}-{n}":
            raise ValueError(f"unexpected model file {path}")
        lines = path.read_text().splitlines()
        expected_rows = 3 if backend == "cpu" else 6
        if len(lines) != expected_rows * (17 if case == "qwen" else 1):
            raise ValueError(f"incomplete trials in {path}")
        if case == "qwen":
            for row in qwen(lines):
                llm(device, case, n, *row)
        else:
            for i, line in enumerate(lines):
                run, pp, tg, ids = line.split(",")
                if release and int(run) != i:
                    raise ValueError(f"unexpected trial {run} in {path}")
                llm(device, case, n, int(run), pp, tg, ids)
        counters = dict(
            re.findall(
                r"(\w+)(?:: |=)(?:Some\()?(\d+)", path.with_suffix(".log").read_text()
            )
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
    schedule = {
        "wind": (4096, 64, 3) if long_run else (256, 8, 10),
        "weather": (2400 if long_run else 1200, 600, 3),
    }
    rows = [] if stages_only else read(sim / "times.csv")
    errors = [] if stages_only else read(sim / "errors.csv")
    drift = read(sim / "drift.csv") if release and long_run else None
    for r in rows:
        expected = schedule[r["case"]][:2]
        if "steps" not in r and "interval" not in r and not (release or long_run):
            # Legacy short reports predate per-trial schedule metadata.
            if any(
                int(e.get("step", 0))
                > schedule["wind" if e.get("field") == "wind" else "weather"][0]
                for e in errors
            ):
                raise ValueError(
                    "long trajectory requires simulation schedule metadata"
                )
            steps, interval = expected
        else:
            if not r.get("steps") or not r.get("interval"):
                raise ValueError(f"missing simulation schedule {r}")
            steps, interval = int(r["steps"]), int(r["interval"])
            if (steps, interval) != expected:
                raise ValueError(f"mixed simulation schedule {r}")
        if release:
            device_bytes = int(r["device_bytes"])
            gpu = r["backend"] in ("black-cuda", "mac-metal")
            if (
                device_bytes < 0
                or int(r["host_bytes"]) < 0
                or (device_bytes > 0) != gpu
            ):
                raise ValueError(f"unexpected simulation memory or backend {r}")
        metrics.append([r["backend"], r["case"], steps, "sample_interval", interval])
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
    if release:
        validate_release(predictions, rows, errors, drift, schedule)
    failures = [
        r
        for r in errors
        if not (
            math.isfinite(float(r["atol"]))
            and 0 <= float(r["max_abs"]) <= float(r["atol"])
        )
    ]
    drift_failures = [
        r
        for r in drift or []
        if not all(
            abs(float(r[k])) <= 1e-4 for k in ("mass_relative", "water_relative")
        )
    ]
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

    if not stages_only:
        fields = "left right field step max_abs atol"
        write(
            out / "failed-checkpoints.csv",
            fields,
            ([r.get(k, "") for k in fields.split()] for r in failures),
        )
    if failures or drift_failures:
        raise ValueError(
            f"{len(failures)} comparisons outside tolerance, {len(drift_failures)} "
            f"conservation failures, first {(failures or drift_failures)[0]}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("target/stress"))
    parser.add_argument("--sim", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--long", action="store_true", help="expect long simulation trajectories"
    )
    parser.add_argument(
        "--release", action="store_true", help="require the full two-host matrix"
    )
    parser.add_argument("--saved-qwen", type=Path)
    parser.add_argument("--stages-only", action="store_true")
    a = parser.parse_args()
    if a.stages_only and a.saved_qwen:
        parser.error("stage reports exclude saved model runs")
    if a.stages_only and (a.long or a.release):
        parser.error("stage reports exclude trajectory and release checks")
    sim = a.sim or Path("target/long" if a.long else "target/simulations")
    out = a.out or a.raw / ("report-long" if a.long else "report")
    report(
        a.raw, sim, out, a.saved_qwen, a.stages_only, long_run=a.long, release=a.release
    )
