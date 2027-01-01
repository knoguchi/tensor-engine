"""Sample process VRAM after the CUDA trajectory benchmark has finished."""

import csv
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[4]
replay = root / "benchmarks/stress/replay"
sys.path.insert(0, str(replay))
from monitor import memory_trial


def main():
    pin = str(root / "benchmarks/performance/on-black")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "steps", "mode", "process_peak_bytes", "samples"])
    for suite, steps, interval, weather_steps in [
        ("simulations", 256, 8, 1200),
        ("long", 4096, 64, 2400),
    ]:
        os.chdir(root / "target" / suite)
        env = dict(
            os.environ, TE_CUDA_REGION_REPLAY="1", TE_LONG=str(int(suite == "long"))
        )
        for case, count, command in [
            ("wind", steps, ["./wind", "cuda", str(interval)]),
            (
                "weather",
                weather_steps,
                [sys.executable, str(replay / "physics/memory.py"), "weather"],
            ),
        ]:
            _, _, peak, samples = memory_trial([pin, *command], env)
            writer.writerow([case, count, "persistent", peak, samples])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
