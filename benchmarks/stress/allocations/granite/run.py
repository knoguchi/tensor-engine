"""Audit Granite allocations independently of timing and NVML sampling."""

import argparse
import csv
import runpy
import sqlite3
import subprocess
import sys
from pathlib import Path
from statistics import median

STRESS = Path(__file__).resolve().parents[2]
PIN = "benchmarks/performance/on-black"
EXAMPLE = "target/release/examples/stress_granite"


def capture(dest):
    dest.mkdir(parents=True, exist_ok=True)
    runpy.run_path(str(STRESS / "bindings/models/run.py"))["granite"](dest)
    for n in (128, 4096):
        subprocess.run(
            [
                PIN,
                "nsys",
                "profile",
                "--trace=cuda",
                "--sample=none",
                "--cpuctxsw=none",
                "--export=sqlite",
                f"--output={dest}/g{n}",
                EXAMPLE,
                "adaptive",
                str(n),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )


def audit(dest):
    with (dest / "granite.csv").open() as f:
        rows = list(csv.DictReader(f))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "prompt",
            "median_ms",
            "peak_bytes",
            "process_peak_bytes",
            "matched_ids",
            "initial_cuMemAllocAsync",
            "initial_cudaMalloc",
            "later_allocations",
            "early_cuMemFreeAsync",
            "total_cuMemFreeAsync",
            "graph_launches",
        ]
    )
    for n in (128, 4096):
        group = [r for r in rows if int(r["prompt"]) == n]
        if [int(r["run"]) for r in group] != list(range(6)):
            raise ValueError("Missing sequences")
        ms = median(
            (int(r["prefill_ns"]) + int(r["decode_ns"])) / 1e6 for r in group[1:]
        )
        path = (dest / f"g{n}.sqlite").resolve()
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as db:
            events = db.execute(
                """SELECT value, start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME
                JOIN StringIds ON nameId = id"""
            ).fetchall()
        first = min(a for api, a, _ in events if api == "cuLaunchKernel")
        last = max(b for api, _, b in events if api.startswith("cuMemcpyDtoHAsync"))
        outputs = sum(api.startswith("cuMemcpyDtoHAsync") for api, *_ in events)
        graphs = sum(api == "cuGraphLaunch" for api, *_ in events)
        if outputs != 6 * 129 or graphs != 772:
            raise ValueError("Expected complete adaptive Granite trace")
        allocs = [
            (api, b)
            for api, _, b in events
            if api.startswith(("cuMemAlloc", "cudaMalloc"))
        ]
        if not allocs or any(
            api.split("_")[0] not in {"cuMemAllocAsync", "cudaMalloc"}
            for api, _ in allocs
        ):
            raise ValueError("Review device allocation APIs in the trace")
        frees = [a for api, a, _ in events if api == "cuMemFreeAsync"]
        writer.writerow(
            [
                n,
                f"{ms:.6f}",
                max(int(r["peak_bytes"]) for r in group),
                max(int(r["process_peak_bytes"]) for r in group),
                sum(int(r["matched_ids"]) for r in group),
                sum(
                    api.startswith("cuMemAllocAsync") and b <= first
                    for api, b in allocs
                ),
                sum(api.startswith("cudaMalloc") and b <= first for api, b in allocs),
                sum(b > first for _, b in allocs),
                sum(a < last for a in frees),
                len(frees),
                graphs,
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        capture(args.dest)
    audit(args.dest)
