"""Compare two release builds using the same TE graph and B737B inputs."""

import csv
import statistics
import subprocess
import sys
from pathlib import Path

from lbm import graph, setup
from wing import wing

with open("initial.bin", "wb") as out:
    for field in setup(wing(20, 48, (96, 256)), 0.07):
        field.tofile(out)
for device in ["cpu", "cuda"]:
    baseline = None
    for stride, root in zip([1, 8], sys.argv[1:], strict=True):
        root = Path(root)
        path = Path("all.te" if stride == 1 else "sampled.te")
        path.write_text(
            graph(256 * 96, 1 / (0.5 + 3 * 0.07 * 48 / 400), steps=32, interval=stride)
        )
        subprocess.run(
            [
                "cc",
                "-O2",
                "-I" + str(root / "tensor-engine/include"),
                "bench_loop.c",
                root / "target/release/libtensor_engine.a",
                "-ldl",
                "-lpthread",
                "-lm",
                "-o",
                "bench_loop",
            ],
            check=True,
        )
        data = subprocess.check_output(["./bench_loop", device, str(stride)], text=True)
        Path(f"{device}-{stride}.csv").write_text(data)
        rows = list(csv.reader(data.splitlines()))
        print(
            device,
            stride,
            statistics.median(float(r[3]) for r in rows),
            max(int(r[4]) for r in rows),
            max(int(r[5]) for r in rows),
            flush=True,
        )
        result = Path("checkpoints.bin").read_bytes()
        if baseline is None:
            baseline = result
        elif baseline != result:
            raise ValueError("checkpoint mismatch")
        Path(f"{device}-samples.bin").write_bytes(result)
