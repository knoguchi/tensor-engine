"""Run on black with three release binaries and the Wide fixture."""

import csv
import itertools
import os
import subprocess
import sys

ids = " ".join(str((4 + 17 * i) % 8191) for i in range(144))
wide, *bins = sys.argv[1:]
if len(bins) != 3:
    raise SystemExit("expected WIDE 7cae2a4-bin 3f466bb-bin 4d00e49-bin")
versions = list(zip(("7cae2a4", "3f466bb", "4d00e49"), bins))
reference = None
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    ["round", "order", "revision", "mode", "trial", "prefill_ns", "decode16_ns", "ids"]
)
for r, order in enumerate(
    itertools.islice(itertools.cycle(itertools.permutations(versions)), 8), 1
):
    if os.environ.get("REVERSE") == "1":
        order = order[::-1]
    for mode in ("fp32", "bf16", "replay"):
        for index, (revision, binary) in enumerate(order, 1):
            cmd = [
                "benchmarks/performance/on-black",
                binary,
                wide,
                ids,
                "--ids",
                "--bench",
                "128",
                "6",
                "--device",
                "cuda",
                "--device-mib",
                "512",
            ]
            if mode == "replay":
                cmd.append("--cuda-replay")
            result = subprocess.check_output(
                cmd,
                text=True,
                env=dict(os.environ, TE_QWEN4_BF16_MIB="96" if mode == "bf16" else "0"),
            )
            pairs = [tuple(map(int, line.split())) for line in result.splitlines()]
            if len(pairs) != 102:
                raise ValueError("incomplete Qwen4 trial")
            for trial in range(6):
                times, predictions = zip(*pairs[trial * 17 : (trial + 1) * 17])
                reference = reference or predictions
                if predictions != reference:
                    raise ValueError((revision, mode, r, trial, predictions))
                writer.writerow(
                    [
                        r,
                        index,
                        revision,
                        mode,
                        trial,
                        times[0],
                        sum(times[1:]),
                        " ".join(map(str, predictions)),
                    ]
                )
