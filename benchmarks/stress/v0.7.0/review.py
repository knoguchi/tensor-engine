"""Compare complete release archives. Keep the absolute release check separate."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "v0.6.0"


def index(path, keys):
    result = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys.split())
            if key in result:
                raise ValueError(f"{path}: duplicate {key}")
            result[key] = row
    if not result:
        raise ValueError(f"{path}: empty")
    return result


def pairs(path, keys):
    old, new = (index(d / path, keys) for d in (BASE, HERE))
    if old.keys() != new.keys():
        raise ValueError(f"{path}: changed coverage {old.keys() ^ new.keys()}")
    for key, row in old.items():
        yield key, row, new[key]


def collect(directory):
    rows = []
    for host in ("mac", "black"):
        for case, count in (("control", 32), ("granite", 4), ("qwen", 16)):
            for rep in range(1, 6 if case == "qwen" else 2):
                source = directory / f"{host}-{case}{rep if rep > 1 else ''}.csv"
                with source.open() as stream:
                    records = list(csv.DictReader(stream))
                if len(records) != count:
                    raise ValueError(f"incomplete control {source}")
                for r in records:
                    rows.append((host, case, rep, *r.values()))
    with (HERE / "controls.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "host",
                "series",
                "round",
                "order",
                "revision",
                "device",
                "workload",
                "size",
                "phase",
                "median_ms",
            ]
        )
        writer.writerows(rows)


def controls():
    groups = defaultdict(lambda: defaultdict(list))
    keys = "host series round order device workload size phase"
    for r in index(HERE / "controls.csv", keys).values():
        key = tuple(
            r[k] for k in ["host", "series", "device", "workload", "size", "phase"]
        )
        expected = "baseline" if r["order"] in ("1", "4") else "candidate"
        if r["revision"] != expected:
            raise ValueError(f"unexpected control order {r}")
        groups[key][expected].append(float(r["median_ms"]))
    with (HERE / "control-summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "host",
                "series",
                "device",
                "workload",
                "size",
                "phase",
                "runs_each",
                "old_ms",
                "new_ms",
                "time_change_pct",
            ]
        )
        for key, runs in sorted(groups.items()):
            n = {"control": 2, "qwen": 10, "granite": 1}[key[1]]
            if len(runs) != 2 or any(len(times) != n for times in runs.values()):
                raise ValueError(f"incomplete controls {key}")
            old, new = (median(runs[k]) for k in ("baseline", "candidate"))
            writer.writerow(
                (*key, n, f"{old:.6f}", f"{new:.6f}", f"{100 * (new / old - 1):+.2f}")
            )


def review():
    changed = []
    times = []
    counters = []
    for run in ("short", "long"):
        checks = {
            "errors": "left right field step",
            "predictions": "device case prompt",
        }
        if run == "long":
            checks["drift"] = "backend step"
        for name, keys in checks.items():
            path = Path(run) / f"{name}.csv"
            data = list(pairs(path, keys))
            differences = [k for k, a, b in data if a != b]
            print(path, len(data), "changed", len(differences))
            changed.extend((path, k) for k in differences)
            if name == "errors":
                for root in (BASE, HERE):
                    errors = index(root / path, keys)
                    failed = [
                        r
                        for r in errors.values()
                        if float(r["max_abs"]) > float(r["atol"])
                    ]
                    with (root / run / "failed-checkpoints.csv").open() as f:
                        if failed != list(csv.DictReader(f)):
                            raise ValueError(f"{root / path}: inconsistent failures")
                    print(root.name, run, "outside tolerance", len(failed))

        for key, a, b in pairs(Path(run) / "timings.csv", "device case size phase"):
            if any(a[k] != b[k] for k in ("units", "samples")):
                raise ValueError(f"incompatible measurements {key}")
            if run == "long" and key[-1] != "trajectory":
                continue  # both reports use the same model trials
            old, new = (float(r["median_ns"]) for r in (a, b))
            overlap = max(float(r["min_ns"]) for r in (a, b)) <= min(
                float(r["max_ns"]) for r in (a, b)
            )
            times.append(
                (
                    *key,
                    f"{old / 1e6:.6f}",
                    f"{new / 1e6:.6f}",
                    f"{100 * (new / old - 1):+.2f}",
                    overlap,
                )
            )
        for key, a, b in pairs(Path(run) / "counters.csv", "device case size counter"):
            if a != b and (run == "short" or key[1] in ("wind", "weather")):
                counters.append((*key, a["value"], b["value"]))
    for key, a, b in pairs("long/placement.csv", "backend stage"):
        if a != b:
            print("placement", key, a, b)
        if key[0].endswith(("-metal", "-cuda")) and int(b["cpu_per_call"]):
            changed.append(("fallback", key))
    for name, columns, rows in [
        (
            "comparison",
            "device case size phase old_ms new_ms time_change_pct ranges_overlap",
            times,
        ),
        ("counter-changes", "device case size counter old new", counters),
    ]:
        with (HERE / f"{name}.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(columns.split())
            writer.writerows(rows)
    if changed:
        raise ValueError(f"{len(changed)} changes, first {changed[0]}")


if __name__ == "__main__":
    review()
    if len(sys.argv) == 2:
        collect(Path(sys.argv[1]))
    controls()
