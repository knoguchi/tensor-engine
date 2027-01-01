"""Summarize alternating independent and batched resident submissions."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
for automatic in (False, True):
    samples = defaultdict(dict)
    with (root / ("auto.csv" if automatic else "cuda.csv")).open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("weights_left", "packed", "k", "positions"))
            trial = int(row["run"]), int(row["round"]), int(row["batched"])
            saved = 0 if automatic and key == ("false", "false", "128", "256") else 2
            if trial in samples[key] or int(row["products_saved"]) != trial[2] * saved:
                raise ValueError(row)
            samples[key][trial] = row

    if len(samples) != 8:
        raise ValueError("incomplete shape matrix")
    with (root / ("auto-summary.csv" if automatic else "summary.csv")).open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "weights_left",
                "packed",
                "k",
                "positions",
                "independent_us",
                "batched_us",
                "paired_time_change_pct",
                "independent_peak",
                "batched_peak",
                "packed_bytes",
            ]
        )
        for key, runs in samples.items():
            if len(runs) != 500:
                raise ValueError(key)
            pairs = [
                [int(runs[j, r, i]["ns"]) for i in (0, 1)]
                for j in range(1, 6)
                for r in range(4, 54)
            ]
            times = [median(x) / 1000 for x in zip(*pairs)]
            change = median(100 * (b / a - 1) for a, b in pairs)
            peaks = [
                max(
                    int(runs[j, r, i]["peak_bytes"])
                    for j in range(1, 6)
                    for r in range(4, 54)
                )
                for i in (0, 1)
            ]
            writer.writerow(
                [*key, *times, round(change, 2), *peaks, runs[1, 4, 1]["packed_bytes"]]
            )
