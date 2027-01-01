"""Alternate the two Metal binaries and reuse the saved llama.cpp trials."""

import argparse
import csv
import os
import subprocess
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wide", type=Path)
parser.add_argument("baseline", type=Path)
parser.add_argument("current", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
with Path(__file__).with_name("metal-vector.csv").open() as file:
    saved = [r for r in csv.DictReader(file) if r["variant"] == "llama"]

with args.output.open("x") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "prompt",
            "variant",
            "round",
            "run",
            "prefill_ns",
            "decode_16_ns",
            "predicted_ids",
        ]
    )
    for n in (32, 128):
        tokens = " ".join(str((4 + i * 17) % 8191) for i in range(n + 16))
        refs = [r for r in saved if int(r["prompt"]) == n]
        (ref,) = {r["predicted_ids"] for r in refs}
        times = {
            "llama": [
                (int(r["prefill_ns"]), int(r["decode_16_ns"]))
                for r in refs
                if int(r["run"]) > 1
            ]
        }
        variants = ["base", "f32", "bf16"]
        for rnd in range(1, n // 16 + 1):
            order = variants if rnd % 2 else variants[::-1]
            for v in order:
                binary = args.baseline if v == "base" else args.current
                run = subprocess.run(
                    [
                        binary.resolve(),
                        args.wide,
                        tokens,
                        "--ids",
                        "--device",
                        "metal",
                        "--device-mib",
                        "512",
                        "--bench",
                        str(n),
                        "6",
                    ],
                    env={
                        **os.environ,
                        "TE_QWEN4_BF16_MIB": "96" if v == "bf16" else "0",
                    },
                    check=True,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                records = [line.split() for line in run.stdout.splitlines()]
                if len(records) != 102:
                    raise ValueError(run.stdout)
                for i in range(6):
                    durations, ids = zip(*records[i * 17 : i * 17 + 17])
                    pp, tg = int(durations[0]), sum(map(int, durations[1:]))
                    writer.writerow([n, v, rnd, i + 1, pp, tg, " ".join(ids)])
                    if " ".join(ids) != ref:
                        raise ValueError((n, v, rnd, i, ids, ref))
                    if i:
                        times.setdefault(v, []).append((pp, tg))
        for v, measurements in times.items():
            pp, tg = map(median, zip(*measurements))
            print(n, v, len(measurements), round(n * 1e9 / pp, 2), round(16e9 / tg, 2))
