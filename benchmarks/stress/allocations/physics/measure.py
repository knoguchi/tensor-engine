"""Measure process memory and count CUDA allocations in separate diagnostic runs."""

import csv
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[4]
replay = root / "benchmarks/stress/replay"
sys.path.insert(0, str(replay))
from monitor import memory_trial


def main():
    pin = str(root / "benchmarks/performance/on-black")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    args = sys.argv[1:]
    count = args == ["probe"]
    if args not in (["probe"], ["peak"]):
        raise SystemExit("expected probe or peak")
    columns = (
        ["allocations", "syncs", "syncs_before_last_alloc"]
        if count
        else ["process_peak_bytes", "samples"]
    )
    writer.writerow(["case", "steps", "mode", *columns])
    mode = os.environ.get("TE_CUDA_REGION_REPLAY", "0")
    if mode not in ("0", "1"):
        raise ValueError(mode)
    for suite, steps, interval, weather_steps in [
        ("simulations", 256, 8, 1200),
        ("long", 4096, 64, 2400),
    ]:
        os.chdir(root / "target" / suite)
        env = dict(
            os.environ, TE_CUDA_REGION_REPLAY=mode, TE_LONG=str(int(suite == "long"))
        )
        for case, count_steps, command in [
            ("wind", steps, ["./wind", "cuda", str(interval)]),
            (
                "weather",
                weather_steps,
                [sys.executable, str(replay / "physics/memory.py"), "weather"],
            ),
        ]:
            if count:
                env["CUDA_INJECTION64_PATH"] = str(root / "target/observer.so")
                p = subprocess.run(
                    [pin, *command],
                    env=env,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if p.returncode or "cuda_allocations," not in p.stderr:
                    raise RuntimeError(p.stderr[-1200:])
                (values,) = [
                    s.split(",")[1:]
                    for s in p.stderr.splitlines()
                    if s.startswith("cuda_allocations,")
                ]
                if not int(values[0]):
                    raise ValueError(values)
            else:
                _, _, peak, samples = memory_trial([pin, *command], env)
                values = [peak, samples]
            writer.writerow(
                [case, count_steps, "replay" if mode == "1" else "direct", *values]
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
