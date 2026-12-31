"""Run C ABI 3 trajectories. See docs/validation.md for the two-host procedure."""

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
from run import simulate

out = root / "target/simulations"
out.mkdir(exist_ok=True, parents=True)
steps = 256


def fixtures():
    y, x = np.indices((96, 256))
    solid = (x - 48) ** 2 + (y - 48) ** 2 < 8**2
    with (out / "initial.bin").open("wb") as f:
        for a in setup(solid, 0.075):
            a.tofile(f)
    (out / "sampled.te").write_text(
        graph(256 * 96, 1 / (0.5 + 3 * 0.075 * 16 / 100), steps=steps, interval=8)
    )
    np.savez(out / "initial.npz", **initial((16, 16, 16), 1000, 500))


def measure():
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
                ["backend", "case", "trial", "ms", "host_bytes", "device_bytes"]
            )
            logs = subprocess.check_output(["./wind", device, "8"], cwd=out, text=True)
            for row in csv.reader(logs.splitlines()):
                writer.writerow([label, "wind", *row[2:]])
            (out / "checkpoints.bin").replace(out / f"{label}.bin")
            for trial in range(1, 4):
                metrics = []
                snapshots = {}

                def observe(t, a, snapshots=snapshots):
                    if t in (600, 1200):
                        for field in STATE + ["pi", "total"]:
                            snapshots[f"{t}_{field}"] = a[field].copy()

                with np.load(out / "initial.npz") as data:
                    simulate(
                        dict(data),
                        1200,
                        0.5,
                        1000,
                        500,
                        device == gpu,
                        observe=observe,
                        metrics=metrics,
                    )
                seconds, host_bytes, device_bytes = metrics[0]
                assert bool(device_bytes) == (device == gpu)
                writer.writerow(
                    [label, "weather", trial, seconds * 1000, host_bytes, device_bytes]
                )
                f.flush()
                if trial == 3:
                    np.savez(out / f"{label}.npz", **snapshots)


def compare():
    backends = ["mac-cpu", "mac-metal", "black-cpu", "black-cuda"]
    with (out / "times.csv").open("w") as f:
        for i, name in enumerate(backends):
            rows = (out / f"{name}.csv").read_text().splitlines(keepends=True)
            f.writelines(rows[int(i > 0) :])

    with (out / "errors.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["left", "right", "field", "step", "max_abs", "atol"])

        def check(field, step, a, b, tol):
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(field)
            writer.writerow([left, right, field, step, float(abs(a - b).max()), tol])
            np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)

        for left, right in combinations(backends, 2):
            a, b = [
                np.memmap(out / f"{name}.bin", dtype="<f4", mode="r").reshape(
                    steps // 8, 9, 96, 256
                )
                for name in (left, right)
            ]
            for i in range(steps // 8):
                check("wind", (i + 1) * 8, a[i], b[i], 1e-5)
            with np.load(out / f"{left}.npz") as x, np.load(out / f"{right}.npz") as y:
                for step in (600, 1200):
                    for field, tol in TOLERANCES.items():
                        key = f"{step}_{field}"
                        check(field, step, x[key], y[key], tol)


if __name__ == "__main__":
    {"fixtures": fixtures, "measure": measure, "compare": compare}[sys.argv[1]]()
