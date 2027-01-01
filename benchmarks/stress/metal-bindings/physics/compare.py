"""Run both policies with one Metal binary and compare the saved fields."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np

BASE = Path("target/metal-bindings/physics")
MODES = ("previous", "persistent")
COUNTERS = ("allocations", "peak_bytes", "builds", "hits", "slot_hits")


def measure(directory, mode, long_run):
    directory.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TE_")}
    env.update(
        TE_LONG=str(int(long_run)),
        TE_METAL_BINDING_TRACE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if mode == "persistent":
        env["TE_METAL_BINDINGS"] = "1"
    with (directory / "log").open("w") as log, (directory / "trace").open("w") as trace:
        subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("measure.py"),
                directory,
                "metal",
            ],
            stdout=log,
            stderr=trace,
            env=env,
            check=True,
        )


def check(directories, steps, weather_steps):
    def same(a, b):
        if not np.isfinite(a).all():
            raise ValueError("nonfinite field")
        np.testing.assert_array_equal(a, b)
        return a.size

    shape = (32 if steps == 256 else 64, 9, 96, 256)
    wind = same(
        *(np.fromfile(d / "mac-metal.bin", "<f4").reshape(shape) for d in directories)
    )
    expected = {
        f"{step}_{name}"
        for step in range(600, weather_steps + 1, 600)
        for name in (
            "rho",
            "theta",
            "vapor",
            "cloud",
            "rain",
            "u",
            "v",
            "w",
            "pi",
            "total",
        )
    }
    with (
        np.load(directories[0] / "mac-metal.npz") as a,
        np.load(directories[1] / "mac-metal.npz") as b,
    ):
        if set(a.files) != expected or set(b.files) != expected:
            raise ValueError("incomplete checkpoints")
        weather = sum(same(a[key], b[key]) for key in expected)
        if weather != len(expected) * 16**3:
            raise ValueError("incomplete field")
    return wind, weather


def counters(directory):
    records = []
    for line in (directory / "trace").read_text().splitlines():
        if line.startswith("metal_bindings,"):
            values = dict(p.split("=") for p in line.split(",")[1:])
            if values["model"] == str(2**64 - 1):
                continue  # Device teardown, independent of the C model releases.
            records.append(tuple(int(values[k]) for k in COUNTERS))
    if len(records) != 13:
        raise ValueError(f"{directory} missing release traces ({len(records)}/13)")
    # Wind releases once. Each weather trial releases four models in order.
    return [records[0]], records[1::4]


def results(directory, mode, steps, weather_steps, checked, trials):
    with (directory / "mac-metal.csv").open() as f:
        rows = list(csv.DictReader(f))
    for i, stats in enumerate(counters(directory)):
        case = ("wind", "weather")[i]
        values = [r for r in rows if r["case"] == case]
        if len(values) != (10 if case == "wind" and steps == 256 else 3):
            raise ValueError("missing trials")
        if any(a <= 0 or p <= 0 for a, p, *_ in stats):
            raise ValueError("missing Metal graph allocations")
        if mode == "previous" and any(b or h or s for _, _, b, h, s in stats):
            raise ValueError("binding cache unexpectedly active on the control")
        if mode == "persistent" and any(not (b and h) for _, _, b, h, _ in stats):
            raise ValueError("no dispatch plan reuse")
        size = (steps, weather_steps)[i]
        for row in values:
            trial = int(row["trial"])
            counts = stats[0 if i == 0 else trial - 1]
            trials.append([case, size, mode, trial, row["ms"], *counts])
        yield [
            case,
            size,
            mode,
            len(values),
            round(median(float(r["ms"]) for r in values), 4),
            max(int(r["host_bytes"]) for r in values),
            max(int(r["device_bytes"]) for r in values),
            *map(max, zip(*stats)),
            checked[i],
            0,
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--report-only", action="store_true")
    actions.add_argument(
        "--reuse-previous",
        action="store_true",
        help="Keep previous-policy snapshots and timings",
    )
    parser.add_argument("--trials", type=Path, help="Write raw timings to a CSV file")
    args = parser.parse_args()
    trials = []
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "steps",
            "mode",
            "trials",
            "median_ms",
            "peak_host_bytes",
            "peak_device_bytes",
            *COUNTERS,
            "checked",
            "max_abs_error",
        ]
    )
    for steps, weather_steps in ((256, 1200), (4096, 2400)):
        directories = [BASE / str(steps) / mode for mode in MODES]
        if not args.report_only:
            order = list(zip(directories, MODES))
            for directory, mode in order if steps == 256 else reversed(order):
                if not (args.reuse_previous and mode == "previous"):
                    measure(directory, mode, steps == 4096)
        checked = check(directories, steps, weather_steps)
        for d, m in zip(directories, MODES):
            writer.writerows(results(d, m, steps, weather_steps, checked, trials))
        sys.stdout.flush()
    if args.trials:
        with args.trials.open("w") as f:
            raw = csv.writer(f, lineterminator="\n")
            raw.writerow(["case", "steps", "mode", "trial", "ms", *COUNTERS])
            raw.writerows(trials)


if __name__ == "__main__":
    main()
