"""Summarize Qwen4 pairs and cross-check Nsight launch totals."""

import csv
import sys
from pathlib import Path
from statistics import median


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report(root):
    kernels = read(root / "kernels.csv")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "backend",
            "prompt",
            "mode",
            "warm_samples",
            "median_ms",
            "min_ms",
            "max_ms",
            "change_pct",
            "peak_bytes",
            "launches",
            "post",
            "mps_products",
            "matched_ids",
        ]
    )
    for backend in ["metal", "cuda"]:
        for n in [32, 128]:
            rounds = 4 if backend == "metal" else n // 16
            for mode in ["off", "on"]:
                rows = [
                    r
                    for r in read(root / f"{backend}-{mode}.csv")
                    if int(r["prompt"]) == n
                ]
                if [(int(r["round"]), int(r["run"])) for r in rows] != [
                    (i, j) for i in range(rounds) for j in range(6)
                ]:
                    raise ValueError("Incomplete sequence series")
                ((count, post, mps),) = {
                    (int(r["launches"]), int(r["post"]), int(r["mps_products"]))
                    for r in rows
                }
                if backend == "cuda":
                    trace = [
                        r
                        for r in kernels
                        if r["mode"] == mode and int(r["prompt"]) == n
                    ]
                    if sum(int(r["launches"]) for r in trace) != count:
                        raise ValueError("Nsight launch total changed")
                samples = [
                    (int(r["prefill_ns"]) + int(r["decode_ns"])) / 1e6
                    for r in rows
                    if r["run"] != "0"
                ]
                ms = median(samples)
                if mode == "off":
                    base = ms
                out.writerow(
                    [
                        backend,
                        n,
                        mode,
                        len(samples),
                        f"{ms:.6f}",
                        min(samples),
                        max(samples),
                        f"{100 * (ms / base - 1):+.2f}",
                        max(int(r["peak_bytes"]) for r in rows),
                        count,
                        post,
                        mps,
                        sum(int(r["matched_ids"]) for r in rows),
                    ]
                )


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
