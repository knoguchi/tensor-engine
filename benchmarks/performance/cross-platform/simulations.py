"""Run C ABI 3 trajectories. See docs/internal/validation.md for the two-host procedure."""

import csv
import os
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root / "examples/lbm"), str(root / "examples/weather")]
from compare import TOLERANCES
from dynamics import STATE, initial
from lbm import graph, setup
from run import inventory, simulate

long_run = os.environ.get("TE_LONG") == "1"
out = root / ("target/long" if long_run else "target/simulations")
out.mkdir(exist_ok=True, parents=True)
steps, interval, trials = (4096, 64, 3) if long_run else (256, 8, 10)
weather_steps = 2400 if long_run else 1200
checkpoints = range(600, weather_steps + 1, 600)


def fixtures():
    y, x = np.indices((96, 256))
    solid = (x - 48) ** 2 + (y - 48) ** 2 < 8**2
    with (out / "initial.bin").open("wb") as f:
        for a in setup(solid, 0.075):
            a.tofile(f)
    (out / "sampled.te").write_text(
        graph(
            256 * 96, 1 / (0.5 + 3 * 0.075 * 16 / 100), steps=steps, interval=interval
        )
    )
    np.savez(out / "initial.npz", **initial((16, 16, 16), 1000, 500))


def measure(wind_trials=trials, weather_trials=3):
    mac = sys.platform == "darwin"
    host, gpu = ("mac", "metal") if mac else ("black", "cuda")
    extra = (
        [
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "MetalPerformanceShaders",
            "-lobjc",
        ]
        if mac
        else []
    )
    subprocess.run(
        [
            "cc",
            "-O2",
            f"-DSTEPS={steps}",
            f"-DINTERVAL={interval}",
            f"-DTRIALS={wind_trials}",
            "-I",
            root / "tensor-engine/include",
            root / "examples/lbm/bench_loop.c",
            root / "target/release/libtensor_engine.a",
            "-ldl",
            "-lpthread",
            "-lm",
            *extra,
            "-o",
            out / "wind",
        ],
        check=True,
    )
    os.chdir(root / "examples/weather")
    subprocess.run(["./build.sh"], check=True)
    devices = sys.argv[2:] or ["cpu", gpu]
    for device in devices:
        if device not in ("cpu", gpu):
            raise ValueError(device)
        label = f"{host}-{device}"
        with (out / f"{label}.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "backend",
                    "case",
                    "trial",
                    "ms",
                    "host_bytes",
                    "device_bytes",
                    "steps",
                    "interval",
                ]
            )
            logs = subprocess.check_output(
                ["./wind", device, str(interval)], cwd=out, text=True
            )
            records = list(csv.reader(logs.splitlines()))
            if len(records) != wind_trials:
                raise ValueError(f"{label} incomplete wind run")
            for row in records:
                if row[:2] != [device, str(interval)]:
                    raise ValueError(f"{label} unexpected wind output {row}")
                writer.writerow([label, "wind", *row[2:], steps, interval])
            (out / "checkpoints.bin").replace(out / f"{label}.bin")
            weather(label, device == gpu, writer, f, weather_trials)


def weather(label, gpu, writer, f, count):
    for trial in range(1, count + 1):
        metrics = []
        snapshots = {}

        def observe(t, a, snapshots=snapshots):
            if t in checkpoints:
                for field in STATE + ["pi", "total"]:
                    snapshots[f"{t}_{field}"] = a[field].copy()

        with np.load(out / "initial.npz") as data:
            simulate(
                dict(data),
                weather_steps,
                0.5,
                1000,
                500,
                gpu,
                observe=observe,
                metrics=metrics,
            )
        seconds, host_bytes, device_bytes = metrics[0]
        if bool(device_bytes) != gpu:
            raise ValueError(f"{label} unexpected device memory {device_bytes}")
        writer.writerow(
            [
                label,
                "weather",
                trial,
                seconds * 1000,
                host_bytes,
                device_bytes,
                weather_steps,
                checkpoints.step,
            ]
        )
        f.flush()
        if trial == count:
            np.savez(out / f"{label}.npz", **snapshots)


def stability():
    """Record the first step that violates a physical check on the extended run."""
    os.chdir(root / "examples/weather")
    subprocess.run(["./build.sh"], check=True)
    mac = sys.platform == "darwin"
    host, device = ("mac", "metal") if mac else ("black", "cuda")
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    if dt not in (0.25, 0.5):
        raise ValueError("choose 0.25 or 0.5 seconds")
    with (out / f"{host}-stability-{dt}.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["backend", "dt", "last_observed_step", "status"])
        for gpu in (False, True):
            last = 0

            def observe(step, values):
                nonlocal last
                last = step

            status = "completed"
            with np.load(out / "initial.npz") as data:
                try:
                    simulate(
                        dict(data), int(1800 / dt), dt, 1000, 500, gpu, observe=observe
                    )
                except ValueError as exc:
                    if str(exc) not in (
                        "sedimentation needs substeps; reduce dt",
                        "nonfinite state",
                        "invalid density or water",
                        "conservation failure",
                    ):
                        raise
                    status = str(exc)
            writer.writerow([f"{host}-{device if gpu else 'cpu'}", dt, last, status])
            f.flush()


def conservation(backends, failures):
    with np.load(out / "initial.npz") as data:
        baseline = inventory(data, 500)
    with (out / "drift.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["backend", "step", "mass_relative", "water_relative"])
        for backend in backends:
            with np.load(out / f"{backend}.npz") as data:
                for step in checkpoints:
                    state = {name: data[f"{step}_{name}"] for name in STATE + ["total"]}
                    drift = inventory(state, 500) / baseline - 1
                    writer.writerow([backend, step, *drift])
                    if not np.isfinite(drift).all() or np.max(abs(drift)) > 1e-4:
                        failures.append((backend, "conservation", step))


def compare():
    backends = ["mac-cpu", "mac-metal", "black-cpu", "black-cuda"]
    with (out / "times.csv").open("w") as f:
        for i, name in enumerate(backends):
            rows = (out / f"{name}.csv").read_text().splitlines(keepends=True)
            if len(rows) != 1 + trials + 3:
                raise ValueError(f"incomplete timing report for {name}")
            for r in csv.DictReader(rows):
                if r["backend"] != name:
                    raise ValueError(f"mislabelled timing report for {name}")
            f.writelines(rows[int(i > 0) :])

    failures = []
    if long_run:
        conservation(backends, failures)
    with (out / "errors.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["left", "right", "field", "step", "max_abs", "atol"])

        def check(field, step, a, b, tol):
            if (
                a.shape != b.shape
                or not np.isfinite(a).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError(field)
            writer.writerow([left, right, field, step, float(abs(a - b).max()), tol])
            if not np.allclose(a, b, atol=tol, rtol=0, equal_nan=False):
                failures.append((left, right, field, step))

        for left, right in combinations(backends, 2):
            a, b = [
                np.memmap(out / f"{name}.bin", dtype="<f4", mode="r").reshape(
                    steps // interval, 9, 96, 256
                )
                for name in (left, right)
            ]
            for i in range(steps // interval):
                check("wind", (i + 1) * interval, a[i], b[i], 1e-5)
            with np.load(out / f"{left}.npz") as x, np.load(out / f"{right}.npz") as y:
                for step in checkpoints:
                    for field, tol in TOLERANCES.items():
                        key = f"{step}_{field}"
                        check(field, step, x[key], y[key], tol)

    if failures:
        raise SystemExit(
            f"{len(failures)} comparisons outside tolerance, first {failures[0]}"
        )


if __name__ == "__main__":
    {
        "fixtures": fixtures,
        "measure": measure,
        "compare": compare,
        "stability": stability,
    }[sys.argv[1]]()
