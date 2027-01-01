"""Repeat the saved Qwen4 CUDA trial layout and check all greedy predictions."""

import csv
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import qwen


def run(wide, output):
    output.mkdir(parents=True, exist_ok=True)
    with (HERE.parent / "baseline/qwen-cuda.csv").open() as f:
        baseline = list(csv.DictReader(f))
    with (output / "cuda.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([*baseline[0], "scan_dispatches_per_run"])
        for n in (32, 128):
            ref = [r for r in baseline if int(r["prompt"]) == n]
            trials = []
            ids = " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16))
            for rnd in sorted({r["round"] for r in ref}, key=int):
                old = [r for r in ref if r["round"] == rnd]
                cmd = [
                    "benchmarks/performance/on-black",
                    "target/release/examples/qwen4",
                    wide,
                    ids,
                    "--ids",
                    "--bench",
                    str(n),
                    str(len(old)),
                    "--device",
                    "cuda",
                    "--device-mib",
                    "512",
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, check=True)
                scans = 17 + (n - 1 + 31) // 32
                count = re.search(r"scan_dispatches: (\d+)", result.stderr)
                if not count or int(count[1]) != scans * len(old):
                    raise ValueError(result.stderr)
                records = list(qwen(result.stdout.splitlines()))
                if len(records) != len(old):
                    raise ValueError("incomplete trial")
                for i, pp, tg, predictions in records:
                    if predictions != old[i]["predicted_ids"]:
                        raise ValueError(
                            f"mismatch at prompt {n} round {rnd} run {i + 1}"
                        )
                    writer.writerow([n, "scan", rnd, i + 1, pp, tg, predictions, scans])
                    if i:
                        trials.append((pp, tg))
            for index, (key, size) in enumerate(
                [("prefill_ns", n), ("decode_16_ns", 16)]
            ):
                old_ns = median(int(r[key]) for r in ref if int(r["run"]) > 1)
                new_ns = median(r[index] for r in trials)
                print(
                    n,
                    key,
                    len(trials),
                    size * 1e9 / old_ns,
                    size * 1e9 / new_ns,
                    old_ns / new_ns - 1,
                )


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
