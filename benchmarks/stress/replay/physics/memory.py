"""Run after run.sh from the repo root, using its CUDA executables and fixtures."""

import csv
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor import memory_trial


def weather():
    sys.path.insert(0, str(root / "benchmarks/performance/cross-platform"))
    import simulations

    os.chdir(root / "examples/weather")
    simulations.weather("nvml", True, csv.writer(sys.stdout), sys.stdout, 1)


def monitor():
    pin = str(root / "benchmarks/performance/on-black")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "steps", "mode", "process_peak_bytes", "samples"])
    for suite, steps, interval, weather_steps in [
        ("simulations", 256, 8, 1200),
        ("long", 4096, 64, 2400),
    ]:
        os.chdir(root / "target" / suite)
        for replay in [0, 1]:
            env = dict(
                os.environ,
                TE_CUDA_REGION_REPLAY=str(replay),
                TE_LONG=str(int(suite == "long")),
            )
            for case, n, command in [
                ("wind", steps, ["./wind", "cuda", str(interval)]),
                (
                    "weather",
                    weather_steps,
                    [sys.executable, str(Path(__file__).resolve()), "weather"],
                ),
            ]:
                _, _, peak, samples = memory_trial([pin, *command], env)
                writer.writerow(
                    [case, n, "replay" if replay else "direct", peak, samples]
                )
                sys.stdout.flush()


if __name__ == "__main__":
    if sys.argv[1:] == ["weather"]:
        weather()
    else:
        monitor()
