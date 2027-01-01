"""Compare a #267 binary and the current one on black, balancing run order."""

import csv
import itertools
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import qwen

with open("benchmarks/stress/qwen-plans/trials.csv") as f:
    expected = {
        int(r["prompt"]): r["ids"]
        for r in csv.DictReader(f)
        if r["device"] == "black-cuda"
    }
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "round",
        "order",
        "prompt",
        "mode",
        "run",
        "prefill_ns",
        "decode16_ns",
        "captures",
        "replays",
        "invalidations",
        "reused",
        "updated",
        "pool_bytes",
        "ids",
    ]
)
for pair, order in enumerate(
    itertools.permutations(["267-replay", "268-replay", "268-direct"]), 1
):
    for n in (32, 128):
        ids = " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16))
        for pos, mode in enumerate(order, 1):
            exe = (
                sys.argv[1] if mode == "267-replay" else "target/release/examples/qwen4"
            )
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
            replay = mode.endswith("replay")
            if replay:
                cmd.append("--cuda-replay")
            p = subprocess.run(
                cmd,
                check=True,
                text=True,
                capture_output=True,
                env=dict(os.environ, TE_CUDA_BINDING_STATS="1", TE_BLACK_CPU="8"),
            )
            data = list(qwen(p.stdout.splitlines()))
            if (
                len(data) != 6
                or any(row[3] != expected[n] for row in data)
                or "P-core CPU 8" not in p.stderr
            ):
                raise ValueError("unexpected result or benchmark affinity")
            counters = [
                int(re.search(k + r": (?:Some\()?(\d+)", p.stderr)[1])
                for k in ("captures", "replays", "invalidations", "peak_pool_bytes")
            ]
            bindings = re.search(r"cuda_bindings reused=(\d+) updated=(\d+)", p.stderr)
            if bool(counters[1]) != replay or replay and not bindings:
                raise ValueError(p.stderr)
            for run, pp, tg, values in data:
                writer.writerow(
                    [
                        pair,
                        pos,
                        n,
                        mode,
                        run,
                        pp,
                        tg,
                        *counters[:3],
                        *(bindings.groups() if bindings else [0, 0]),
                        counters[3],
                        values,
                    ]
                )
            sys.stdout.flush()
