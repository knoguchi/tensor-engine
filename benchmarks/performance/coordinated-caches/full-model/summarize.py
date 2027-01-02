"""Summarize paired full-model queries and separately traced repeat reads."""

import argparse
import csv
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
import re
from statistics import mean
import sys


def rows(path):
    with path.open() as stream:
        return [{key: value if key == "mode" else int(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]


def nearest_p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def summarize(directory):
    models = defaultdict(list)
    predictions = defaultdict(set)
    for run in sorted(directory.glob("[1-9]-*.csv")):
        for row in rows(run):
            models[row["mode"], row["model"]].append(row)
            predictions[row["model"]].add((row["first_id"], row["next_id"]))
    if not models or any(len(ids) != 1 for ids in predictions.values()):
        raise ValueError("missing requests or prediction mismatch")
    for model in predictions:
        if len(models["private", model]) != len(models["shared", model]):
            raise ValueError(f"incomplete paired runs for model {model}")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("policy", "model", "queries", "p95_s", "mean_s", "logical_gib",
                     "first_id", "next_id", "jain_service"))
    for mode in ("private", "shared"):
        group = sorted((model, group) for (policy, model), group in models.items() if policy == mode)
        times = [[(r["prefill_ns"] + r["decode_ns"]) / 1e9 for r in batch] for _, batch in group]
        rates = [1 / mean(t) for t in times]
        jain = sum(rates) ** 2 / (len(rates) * sum(rate ** 2 for rate in rates))
        for (model, batch), samples in zip(group, times):
            ids = next(iter(predictions[model]))
            logical = sum(row["logical_bytes"] for row in batch) / 2**30
            writer.writerow((mode, model, len(batch), f"{nearest_p95(samples):.6f}",
                             f"{mean(samples):.6f}", f"{logical:.6f}", *ids, f"{jain:.6f}"))


CALL = re.compile(r"^(lseek|read|pread64)\((\d+)<([^>]+)>, (.*)\)\s+=\s+(-?\d+)(?:\s|$)")


def trace(directory, checkpoints):
    files = set()
    for checkpoint in checkpoints:
        manifest = json.loads((checkpoint / "packed-checkpoint.json").read_text())
        files.update(str((checkpoint / file).resolve(strict=True)) for file in manifest["files"])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("policy", "queries", "logical_bytes", "distinct_bytes", "reread_bytes"))
    for mode in ("private", "shared"):
        ranges = defaultdict(list)
        for path in sorted(directory.glob(f"trace-{mode}.[0-9]*")):
            offsets = {}
            with path.open() as stream:
                for line in stream:
                    match = CALL.match(line)
                    if not match:
                        continue
                    call, fd, file, arguments, size = match.groups()
                    size = int(size)
                    if file not in files or size < 0:
                        continue
                    if call == "lseek":
                        offsets[fd, file] = size
                    elif size:
                        if call == "pread64":
                            offset = int(arguments.rsplit(", ", 1)[1])
                        else:
                            offset = offsets[fd, file]
                            offsets[fd, file] = offset + size
                        ranges[file].append((offset, offset + size))
        logical = distinct = 0
        for intervals in ranges.values():
            end = 0
            for start, stop in sorted(intervals):
                logical += stop - start
                distinct += max(0, stop - max(end, start))
                end = max(end, stop)
        requests = rows(directory / f"trace-{mode}.csv")
        reported = sum(row["logical_bytes"] for row in requests)
        if not ranges or logical != reported:
            raise ValueError(f"{mode} trace read {logical} bytes but TE reported {reported}")
        writer.writerow((mode, len(requests), logical, distinct, logical - distinct))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", type=Path, nargs="+", metavar="CHECKPOINT")
    args = parser.parse_args()
    if args.trace:
        trace(args.directory, args.trace)
    else:
        summarize(args.directory)
