"""Compare the black rerun with #244 and the original #263 run."""

import csv
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
original = here.parent
baseline = original.parent / "v0.6.0"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def timings(root):
    data = {}
    for length in ("short", "long"):
        for r in rows(root / length / "timings.csv"):
            if not r["device"].startswith("black-"):
                continue
            key = tuple(r[k] for k in ("device", "case", "size", "phase"))
            if key in data and data[key] != r:
                raise ValueError(f"model trials differ between reports for {key}")
            data[key] = r
    return data


def compare():
    for path in (
        "short/errors.csv",
        "long/errors.csv",
        "long/drift.csv",
        "short/predictions.csv",
        "long/predictions.csv",
        "short/failed-checkpoints.csv",
        "long/failed-checkpoints.csv",
    ):
        for ref in (original, baseline):
            if rows(here / path) != rows(ref / path):
                raise ValueError(f"changed results in {path} against {ref}")
    for length in ("short", "long"):

        def counters(root, length=length):
            return [
                r
                for r in rows(root / length / "counters.csv")
                if r["counter"] != "prepare_ns"
            ]

        if counters(here) != counters(original) or counters(here) != counters(baseline):
            raise ValueError(f"resource differences in {length}")
    old, first, current = map(timings, (baseline, original, here))
    if not old or not old.keys() == first.keys() == current.keys():
        raise ValueError("incomplete rerun")
    with (here / "comparison.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "device",
                "case",
                "size",
                "phase",
                "v060_ms",
                "initial_ms",
                "rerun_ms",
                "vs_v060_time_pct",
                "vs_initial_time_pct",
            ]
        )
        for key, r in current.items():
            group = [old[key], first[key], r]
            if len({(v["units"], v["samples"]) for v in group}) != 1:
                raise ValueError(key)
            a, b, c = [float(v["median_ns"]) / 1e6 for v in group]
            writer.writerow(
                [
                    *key,
                    a,
                    b,
                    c,
                    round((c / a - 1) * 100, 2),
                    round((c / b - 1) * 100, 2),
                ]
            )
    data = rows(here / "idle-pairs.csv")
    if len(data) != 32:
        raise ValueError("expected 16 revision pairs")
    for metric in ("prefill_ms", "decode_ms"):
        ratios = []
        for i in range(1, 17):
            times = {
                r["revision"]: float(r[metric]) for r in data if int(r["pair"]) == i
            }
            ratios.append(100 * (times["candidate"] / times["baseline"] - 1))
        print(metric, "paired median time change (%)", round(median(ratios), 2))
    busy = [float(r["sibling_busy_pct"]) for r in data]
    print("CPU 9 busy (%) median, max", median(busy), max(busy))


def controls():
    data = (
        rows(here / "llms1.csv")
        + rows(here / "llms2.csv")
        + rows(here / "cpu-granite.csv")
    )
    for key in sorted(
        {(r["device"], r["workload"], r["size"], r["phase"]) for r in data}
    ):
        values = []
        for label in ("baseline", "candidate"):
            samples = [
                float(r["median_ms"])
                for r in data
                if r["revision"] == label
                and (r["device"], r["workload"], r["size"], r["phase"]) == key
            ]
            if len(samples) != (1 if key[1] == "granite" else 4):
                raise ValueError(key)
            values.append(median(samples))
        print(
            *key, "median time change (%)", round(100 * (values[1] / values[0] - 1), 2)
        )


if __name__ == "__main__":
    compare()
    controls()
