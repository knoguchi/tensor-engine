"""Run paired CUDA controls on black with both binaries available."""

import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import qwen

with open("benchmarks/stress/qwen-routing/trials.csv") as f:
    expected = {
        int(r["prompt"]): r["ids"]
        for r in csv.DictReader(f)
        if r["device"] == "black-cuda"
    }
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    ["pair", "order", "prompt", "version", "cold_ns", "prefill_ns", "decode16_ns"]
)
for pair in range(8):
    for n in (32, 128):
        ids = " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16))
        for order, version in enumerate(
            ([266, 267] if pair % 2 == 0 else [267, 266]), 1
        ):
            exe = sys.argv[1] if version == 266 else "target/release/examples/qwen4"
            cmd = [
                "benchmarks/performance/on-black",
                exe,
                os.environ["WIDE"],
                ids,
                "--ids",
                "--bench",
                str(n),
                "6",
                "--device",
                "cuda",
            ]
            p = subprocess.run(cmd, check=True, text=True, capture_output=True)
            data = list(qwen(p.stdout.splitlines()))
            if (
                len(data) != 6
                or any(row[3] != expected[n] for row in data)
                or "P-core CPU 8" not in p.stderr
            ):
                raise ValueError("unexpected result or benchmark affinity")
            writer.writerow(
                [
                    pair + 1,
                    order,
                    n,
                    version,
                    data[0][1],
                    *(median(r[i] for r in data[1:]) for i in (1, 2)),
                ]
            )
            sys.stdout.flush()
