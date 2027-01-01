"""Audit release reports against the archived numerical results and paired trials."""

import csv
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def compare(path, reference, keys):
    def indexed(file):
        data = rows(file)
        result = {tuple(row[k] for k in keys): row for row in data}
        if not data or len(data) != len(result):
            raise ValueError(f"empty or duplicate rows in {file}")
        return result

    old, new = indexed(reference), indexed(path)
    if old.keys() != new.keys():
        raise ValueError(f"{path}: coverage differs {old.keys() ^ new.keys()}")
    changed = [k for k in old if old[k] != new[k]]
    print(path.parent.name, path.name, len(new), "changed", len(changed), changed[:3])
    return bool(changed)


def paired():
    expected = next(
        x["ids"]
        for x in rows(here / "short/predictions.csv")
        if x["case"] == "qwen" and x["prompt"] == "128" and x["device"] == "black-cuda"
    )
    versions = ("7cae2a4", "3f466bb", "4d00e49")
    samples = {}
    for source in ("interleave.csv", "reverse.csv"):
        data = rows(here / source)
        if len(data) != 432 or any(x["ids"] != expected for x in data):
            raise ValueError(f"{source}: invalid coverage or predictions")
        for x in data:
            key = (source, int(x["round"]), x["mode"], x["revision"], int(x["trial"]))
            if key in samples:
                raise ValueError(f"duplicate {key}")
            samples[key] = x
    for mode in ("fp32", "bf16", "replay"):
        for metric, tokens in (("prefill_ns", 128), ("decode16_ns", 16)):
            rates = []
            for version in versions:
                runs = []
                for i in range(1, 9):
                    forward, reverse = [
                        [samples[file, i, mode, version, t] for t in range(6)]
                        for file in ("interleave.csv", "reverse.csv")
                    ]
                    if int(forward[0]["order"]) + int(reverse[0]["order"]) != 4:
                        raise ValueError("execution order was not reversed")
                    runs.extend(
                        [
                            [int(x[metric]) for x in trial[1:]]
                            for trial in (forward, reverse)
                        ]
                    )
                rates.append([tokens * 1e9 / median(run) for run in runs])
                print(
                    mode,
                    metric,
                    version,
                    round(tokens * 1e9 / median(ns for run in runs for ns in run)),
                )
            for a, b in ((0, 1), (1, 2), (0, 2)):
                delta = [100 * (y / x - 1) for x, y in zip(rates[a], rates[b])]
                print(
                    versions[a],
                    versions[b],
                    "median/min/max (%)",
                    *[round(f(delta), 2) for f in (median, min, max)],
                    "slower",
                    sum(d < 0 for d in delta),
                )


if __name__ == "__main__":
    baseline = here.parent / "baseline"
    prior = here.parents[1] / "performance/cross-platform/v0.5.0"
    changes = compare(here / "long/drift.csv", prior / "drift.csv", ("backend", "step"))
    for schedule, reference in (("short", baseline), ("long", prior)):
        changes |= compare(
            here / schedule / "predictions.csv",
            baseline / "predictions.csv",
            ("device", "case", "prompt"),
        )
        changes |= compare(
            here / schedule / "errors.csv",
            reference / "errors.csv",
            ("left", "right", "field", "step"),
        )
    paired()
    if changes:
        raise SystemExit("numerical changes require review")
