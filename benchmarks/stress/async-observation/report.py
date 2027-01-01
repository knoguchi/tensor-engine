"""Validate paired GPU observations and report warm medians through drain."""

import csv
from pathlib import Path
from statistics import median
import sys

KEY = "m k n observed_bytes".split()
TRIAL = KEY + "overlap trial total_ns observation_ns drain_ns ledger_peak_bytes max_abs".split()
RECOVERY = KEY + "rejections cancellations successful_retries pending_bytes".split()


def key(row):
    return tuple(int(row[k]) for k in KEY)


def load(folder, filename, prefix, fields):
    log = folder / "time.log"
    if log.exists():
        text = log.read_text()
        if "test result: ok. 1 passed" not in text:
            raise ValueError("incomplete test run")
        lines = [line.split(prefix, 1)[1] for line in text.splitlines() if prefix in line]
        with (folder / filename).open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(csv.reader(lines))
    with (folder / filename).open() as f:
        return list(csv.DictReader(f))


def main(folder):
    trials = load(folder, "trials.csv", "observe262,", TRIAL)
    recovery = load(folder, "recovery.csv", "recovery262,", RECOVERY)
    expected = {
        (m, k, n, size)
        for m, k, n in [(64, 64, 64), (512, 256, 256), (1024, 1024, 256)]
        for size in (4, m*k//4, m*k*4)
    }
    if len(recovery) != len(expected) or {key(r) for r in recovery} != expected:
        raise ValueError("incomplete recovery sweep")
    for r in recovery:
        if [int(r[k]) for k in RECOVERY[4:]] != [1, 1, 2, 0]:
            raise ValueError(r)
    if len(trials) != len(expected) * 40:
        raise ValueError("incomplete timing sweep")
    fields = ["total_ns", "observation_ns", "drain_ns", "ledger_peak_bytes"]
    with (folder / "comparison.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(KEY + [f"{mode}_{field}" for mode in ("sync", "async") for field in fields]
                        + ["speedup", "max_abs"])
        for shape in sorted(expected):
            values = []
            for mode in ("false", "true"):
                subset = [r for r in trials if key(r) == shape and r["overlap"] == mode]
                if sorted(int(r["trial"]) for r in subset) != list(range(20)):
                    raise ValueError((shape, mode))
                for r in subset:
                    if float(r["max_abs"]) != 0 or int(r["observation_ns"]) + int(r["drain_ns"]) > int(r["total_ns"]):
                        raise ValueError(r)
                values.extend(median(int(r[k]) for r in subset) for k in fields[:3])
                peak = max(int(r["ledger_peak_bytes"]) for r in subset)
                if not 0 < peak <= 64 << 20:
                    raise ValueError((shape, peak))
                values.append(peak)
            speedup = round(values[0] / values[4], 4)
            writer.writerow([*shape, *values, speedup, 0])
            print(*shape, *values, speedup)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
