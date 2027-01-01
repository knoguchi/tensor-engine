"""Compare the stock wind and weather graphs on one local GPU."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MAC = sys.platform == "darwin"
BACKEND = "mac-metal" if MAC else "black-cuda"
OUT = ROOT / "target/reduction/physics" / BACKEND
PIN = [] if MAC else [ROOT / "benchmarks/performance/on-black"]
OBSERVER = OUT / "launches.so"


def child():
    sys.path.insert(0, str(ROOT / "benchmarks/performance/cross-platform"))
    import simulations

    simulations.out = Path(sys.argv[1])
    if sys.argv[2] == "weather":
        os.chdir(ROOT / "examples/weather")
        simulations.weather("diagnostic", True, csv.writer(sys.stdout), sys.stdout, 1)
    else:
        simulations.fixtures()
        simulations.measure()


def cuda_diagnostics(path, interval, env):
    sys.path.insert(0, str(ROOT / "benchmarks/stress/replay"))
    from monitor import memory_trial

    for name, cmd in [
        ("wind", ["./wind", "cuda", str(interval)]),
        ("weather", [sys.executable, Path(__file__).resolve(), path, "weather"]),
    ]:
        with (path / f"{name}.launches").open("w") as log:
            subprocess.run(
                PIN + cmd,
                cwd=path,
                env=dict(env, CUDA_INJECTION64_PATH=str(OBSERVER)),
                stdout=subprocess.DEVNULL,
                stderr=log,
                check=True,
            )
        # Keep CUPTI overhead out of the memory and timing measurements.
        old = Path.cwd()
        try:
            os.chdir(path)
            _, _, peak, samples = memory_trial(PIN + cmd, env)
        finally:
            os.chdir(old)
        (path / f"{name}.memory").write_text(f"{peak},{samples}\n")


def measure(path, mode, interval):
    path.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TE_")}
    env.update(TE_LONG=str(int(interval == 64)), PYTHONDONTWRITEBYTECODE="1")
    if mode == "off":
        env["TE_DISABLE_REDUCTION_FUSION"] = "1"
    if MAC:
        env["TE_METAL_BINDING_TRACE"] = "1"
    else:
        env["TE_CUDA_REGION_TRACE"] = "1"
    with (path / "log").open("w") as log, (path / "trace").open("w") as trace:
        subprocess.run(
            PIN
            + [sys.executable, Path(__file__).resolve(), path, BACKEND.split("-")[1]],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=trace,
            check=True,
        )
    if not MAC:
        cuda_diagnostics(path, interval, env)


def compare(paths, frames, weather_steps):
    def same(a, b):
        if not np.isfinite(a).all():
            raise ValueError("nonfinite field")
        np.testing.assert_array_equal(a, b)
        return a.size

    shape = (frames, 9, 96, 256)
    wind = same(
        *(np.fromfile(d / f"{BACKEND}.bin", "<f4").reshape(shape) for d in paths)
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
        np.load(paths[0] / f"{BACKEND}.npz") as a,
        np.load(paths[1] / f"{BACKEND}.npz") as b,
    ):
        if set(a.files) != expected or set(b.files) != expected:
            raise ValueError("incomplete checkpoints")
        weather = sum(
            same(a[k].reshape(16, 16, 16), b[k].reshape(16, 16, 16)) for k in expected
        )
    return wind, weather


def trace(path, tag):
    rows = [
        dict(p.split("=") for p in line.split(",")[1:])
        for line in (path / "trace").read_text().splitlines()
        if line.startswith(tag + ",")
    ]
    rows = [r for r in rows if r["model"] != str(2**64 - 1)]
    if len(rows) != 13:
        raise ValueError((path, tag, len(rows)))
    # One wind model, then four weather models per trial on a fresh device.
    return [rows[0]], rows[1::4]


def cuda_counts(path, name):
    (row,) = [
        s
        for s in (path / f"{name}.launches").read_text().splitlines()
        if s.startswith("launches,")
    ]
    _, kernels, graphs = row.split(",")
    if int(graphs):
        raise ValueError("expected direct submission")
    peak, samples = map(int, (path / f"{name}.memory").read_text().split(","))
    return int(kernels), peak, samples


def report(path, n, weather, mode, checked, trials):
    with (path / f"{BACKEND}.csv").open() as f:
        timings = list(csv.DictReader(f))
    counters = trace(path, "metal_bindings" if MAC else "cuda_regions")
    for i, (name, steps) in enumerate([("wind", n), ("weather", weather)]):
        rows = [r for r in timings if r["case"] == name]
        if len(rows) != (10 if i == 0 and n == 256 else 3):
            raise ValueError("unexpected trial count")
        for r in rows:
            trials.writerow([BACKEND, name, steps, mode, r["trial"], r["ms"]])
        runs = len(rows) + 1 if name == "wind" else 1
        # The reduction count is cumulative per device at model release.
        (fused,) = {int(row["reduction_dispatches"]) for row in counters[i]}
        if MAC:
            if any(int(row["mps_products"]) for row in counters[i]):
                raise ValueError("MPS internal dispatch count unavailable")
            (launches,) = {int(row["dispatches"]) for row in counters[i]}
            peak = max(int(row["peak_bytes"]) for row in counters[i])
            samples = ""
        else:
            launches, peak, samples = cuda_counts(path, name)
        if not launches or not peak or (mode == "off" and fused):
            raise ValueError((name, launches, peak, fused))
        yield [
            BACKEND,
            name,
            steps,
            mode,
            len(rows),
            round(median(float(r["ms"]) for r in rows), 4),
            runs,
            launches,
            fused,
            max(int(r["host_bytes"]) for r in rows),
            max(int(r["device_bytes"]) for r in rows),
            peak,
            samples,
            checked[i],
            0,
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--trials", type=Path, required=True)
    args = parser.parse_args()
    if not MAC and not args.report_only:
        OUT.mkdir(parents=True, exist_ok=True)
        cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
        subprocess.run(
            [
                "cc",
                "-O2",
                "-shared",
                "-fPIC",
                f"-I{cuda}/include",
                HERE / "launches.c",
                f"-L{cuda}/lib64",
                "-lcupti",
                "-o",
                OBSERVER,
            ],
            check=True,
        )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "backend",
            "case",
            "steps",
            "mode",
            "trials",
            "median_ms",
            "trajectories_counted",
            "launches",
            "reduction_dispatches",
            "peak_host_bytes",
            "peak_device_bytes",
            "metal_pool_or_nvml_bytes",
            "nvml_samples",
            "checked",
            "max_abs_error",
        ]
    )
    with args.trials.open("w") as f:
        trials = csv.writer(f, lineterminator="\n")
        trials.writerow(["backend", "case", "steps", "mode", "trial", "ms"])
        for steps, interval, weather in [(256, 8, 1200), (4096, 64, 2400)]:
            paths = {mode: OUT / str(steps) / mode for mode in ("off", "on")}
            if not args.report_only:
                for mode in paths if steps == 256 else reversed(paths):
                    measure(paths[mode], mode, interval)
            checked = compare(list(paths.values()), steps // interval, weather)
            for mode, path in paths.items():
                writer.writerows(report(path, steps, weather, mode, checked, trials))
            sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] in ("weather", "metal", "cuda"):
        child()
    else:
        main()
