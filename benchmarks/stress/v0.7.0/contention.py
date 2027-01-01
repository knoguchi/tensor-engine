"""Alternate Qwen4 revisions and sample activity on black's sibling CPU."""

import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import qwen

if os.sched_getaffinity(0) != {8}:
    raise SystemExit("use benchmarks/performance/on-black with CPU 8")
siblings = Path("/sys/devices/system/cpu/cpu8/topology/thread_siblings_list")
if siblings.read_text().strip() not in {"8-9", "8,9"}:
    raise SystemExit("review CPU topology")


def snapshot():
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu9 "):
            ticks = list(map(int, line.split()[1:9]))
            return sum(ticks), sum(ticks) - ticks[3] - ticks[4]
    raise ValueError("missing CPU 9")


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    ["pair", "order", "revision", "sibling_busy_pct", "prefill_ms", "decode_ms"]
)
ids = " ".join(str((4 + 17 * i) % 8191) for i in range(144))
reference = None
trees = [("baseline", Path(sys.argv[1])), ("candidate", Path.cwd())]
for pair in range(1, 17):
    for order, (label, tree) in enumerate(trees, 1):
        start, busy = snapshot()
        result = subprocess.check_output(
            [
                tree / "target/release/examples/qwen4",
                os.environ["WIDE"],
                ids,
                "--ids",
                "--bench",
                "128",
                "21",
                "--device",
                "cuda",
            ],
            text=True,
        )
        end, used = snapshot()
        runs = list(qwen(result.splitlines()))
        reference = reference or runs[0][3]
        if len(runs) != 21 or any(r[3] != reference for r in runs):
            raise ValueError((pair, label))
        times = [median(r[i] for r in runs[1:]) / 1e6 for i in (1, 2)]
        writer.writerow(
            [pair, order, label, round(100 * (used - busy) / (end - start), 2), *times]
        )
        sys.stdout.flush()
    trees.reverse()
