"""Run one CUDA weather trajectory against the saved long-run initial conditions."""
import os
from contextlib import redirect_stdout
import sys
from pathlib import Path

import numpy as np

fixture = Path(sys.argv[1]).resolve(strict=True)
weather = Path.cwd() / "examples/weather"
sys.path.insert(0, str(weather))
os.chdir(weather)
from run import simulate

with np.load(fixture) as data, redirect_stdout(sys.stderr):
    metrics = []
    simulate(dict(data), 2400, 0.5, 1000, 500, True, metrics=metrics)
seconds, _, device_bytes = metrics[0]
if device_bytes == 0:
    raise RuntimeError("weather control did not execute on CUDA")
print(f"{seconds * 1000:.6f}")
