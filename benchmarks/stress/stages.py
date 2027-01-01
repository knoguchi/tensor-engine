"""Short component probes. No long trajectories or application timing."""

import csv
import os
import sys
from itertools import pairwise
from pathlib import Path
from time import perf_counter_ns

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "examples" / d) for d in ("weather", "lbm")]
from dynamics import BASE, STATE, initial, stage
from graph import Runner
from kessler import physics
from lbm import solve


def weather(gpu):
    os.chdir(root / "examples/weather")
    a = initial((16, 16, 16), 1000, 500)
    a.update({old: a[k] for old, k in zip(BASE, STATE)})
    stages = [(f"rk{i}", stage(0.5 / j, 1000, 500)) for i, j in enumerate((3, 2, 1), 1)]
    for name, graph in stages + [("physics", physics(0.5, 500))]:
        # Freeze the input for each stage. Include host I/O on both GPUs.
        plan = Runner(graph, a, gpu)
        try:
            for i in range(9):
                start = perf_counter_ns()
                result = plan(a)
                elapsed = perf_counter_ns() - start
                if i == 0:
                    reference = result
                for k, x in result.items():
                    if not np.isfinite(x).all() or not np.array_equal(x, reference[k]):
                        raise ValueError((name, k))
                yield name, i, elapsed, *plan.peak
            a.update(result)
        finally:
            plan.close()


def wind(gpu):
    os.chdir(root / "examples/lbm")
    y, x = np.indices((96, 256))
    solid = (x - 48) ** 2 + (y - 48) ** 2 < 8**2
    # Sample every step so the interval includes submission and readback.
    stamps = []
    solve(
        solid, 0.075, 100, 16, 10, 1, lambda *_: stamps.append(perf_counter_ns()), gpu
    )
    if len(stamps) != 10:
        raise ValueError("missing wind samples")
    for i, (a, b) in enumerate(pairwise(stamps)):
        yield "wind_step", i, b - a, "", ""


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["stage", "run", "ns", "host_bytes", "device_bytes"])
    gpu = sys.argv[1] != "cpu"
    writer.writerows(wind(gpu))
    writer.writerows(weather(gpu))
