"""Compare all sampled states. Run from the repository root."""

import csv
import sys
from pathlib import Path
from statistics import median

import numpy as np

base = Path("target/physics-replay")
modes = ("direct", "replay")


def counters(prefix, mode):
    stats = []
    for line in (base / mode / f"{prefix}.trace").read_text().splitlines():
        if line.startswith("cuda_regions,"):
            record = dict(part.split("=") for part in line.split(",")[1:])
            stats.append(
                tuple(int(record[k]) for k in ("captures", "replays", "invalidations"))
            )
    if mode == "direct" and not stats:  # Unmodified #229 has no replay code.
        return [(0, 0, 0)] * 4
    if len(stats) != 13:
        raise ValueError(f"missing model statistics for {prefix}, {mode}: {stats}")
    # One wind model and four weather models per trajectory. The selected
    # device is replaced when a new set of weather models is constructed.
    # The first release snapshots the complete trajectory before teardown.
    result = [stats[0]] + stats[1::4]
    if mode == "direct" and any(any(t) for t in result):
        raise ValueError("unexpected replay on the control")
    return result


def compare(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid snapshot")
    np.testing.assert_array_equal(a, b)
    return a.size, float(np.max(abs(a - b)))


def results(prefix, wind_steps, weather_steps):
    direct, replay = [base / mode for mode in modes]
    n = 256 * 96 * 9 * (32 if wind_steps == 256 else 64)
    wind = compare(
        *(np.fromfile(d / f"{prefix}.bin", "<f4").reshape(n) for d in (direct, replay))
    )
    with np.load(direct / f"{prefix}.npz") as a, np.load(replay / f"{prefix}.npz") as b:
        expected = {
            f"{step}_{name}"
            for step in range(600, weather_steps + 1, 600)
            for name in [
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
            ]
        }
        if set(a.files) != expected or set(b.files) != expected:
            raise ValueError("incomplete weather snapshots")
        fields = [compare(a[key], b[key]) for key in a.files]
        if any(count != 16**3 for count, _ in fields):
            raise ValueError("incomplete weather field")
        weather = sum(x[0] for x in fields), max(x[1] for x in fields)
    for mode in modes:
        with (base / mode / f"{prefix}.csv").open() as f:
            rows = list(csv.DictReader(f))
        counts = counters(prefix, mode)
        for case, steps, accuracy in (
            ("wind", wind_steps, wind),
            ("weather", weather_steps, weather),
        ):
            values = [r for r in rows if r["case"] == case]
            if len(values) != (10 if case == "wind" and wind_steps == 256 else 3):
                raise ValueError("missing trials")
            stats = counts[:1] if case == "wind" else counts[1:]
            if len(set(stats)) != 1:
                raise ValueError(f"inconsistent counters: {stats}")
            yield [
                case,
                steps,
                mode,
                len(values),
                round(median(float(r["ms"]) for r in values), 4),
                max(int(r["host_bytes"]) for r in values),
                max(int(r["device_bytes"]) for r in values),
                *stats[0],
                *accuracy,
            ]


if __name__ == "__main__":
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
            "captures",
            "replays",
            "invalidations",
            "checked",
            "max_abs_error",
        ]
    )
    writer.writerows(results("simulations", 256, 1200))
    writer.writerows(results("long", 4096, 2400))
