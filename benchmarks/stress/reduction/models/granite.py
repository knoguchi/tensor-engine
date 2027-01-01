"""Verify the independent Granite path, including kernels inside CUDA graphs."""

import argparse
import csv
import re
import runpy
import sqlite3
import subprocess
import sys
from pathlib import Path
from statistics import median

STRESS = Path(__file__).resolve().parents[2]


def metal(gguf):
    api = runpy.run_path(str(STRESS / "metal-bindings/models/run.py"))
    api["verify"](
        gguf, "087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8"
    )
    for n in (128, 4096):
        p, counts, rows = api["granite"](n, 1, gguf)
        launches = list(map(int, re.findall(r"dispatches=(\d+)", p.stderr)))
        if (
            len(launches) != 6
            or [r[-1] for r in rows] != [api["reference"]()["granite", n]] * 6
        ):
            raise ValueError(p.stderr)
        print(
            "metal",
            n,
            median((int(r[1]) + int(r[2])) / 1e6 for r in rows[1:]),
            counts[1],
            launches[-1],
            774,
            sep=",",
            flush=True,
        )


def cuda(dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (STRESS / "baseline/predictions.csv").open() as f:
        refs = {
            row["prompt"]: row["ids"]
            for row in csv.DictReader(f)
            if row["case"] == "granite" and row["device"] == "black-direct"
        }
    baseline = STRESS / "allocations/granite/audit.csv"
    with baseline.open() as f:
        for row in csv.DictReader(f):
            n = row["prompt"]
            path = dest / f"g{n}"
            if not path.with_suffix(".sqlite").exists():
                with path.with_suffix(".out").open("w") as out:
                    subprocess.run(
                        [
                            "benchmarks/performance/on-black",
                            "nsys",
                            "profile",
                            "--cuda-graph-trace=node",
                            "--trace=cuda",
                            "--sample=none",
                            "--cpuctxsw=none",
                            "--export=sqlite",
                            "-o",
                            path,
                            "target/release/examples/stress_granite",
                            "adaptive",
                            n,
                        ],
                        stdout=out,
                        check=True,
                    )
            lines = path.with_suffix(".out").read_text().splitlines()
            ids = [line.split(",")[-1] for line in lines if re.match(r"^[0-5],", line)]
            if ids != [refs[n]] * 6:
                raise ValueError("Granite prediction mismatch")
            with sqlite3.connect(
                f"{path.with_suffix('.sqlite').resolve().as_uri()}?mode=ro", uri=True
            ) as db:
                count, nodes = db.execute(
                    "select count(*), sum(coalesce(graphNodeId,0)!=0) from CUPTI_ACTIVITY_KIND_KERNEL"
                ).fetchone()
            if not nodes:
                raise ValueError("Expected full graph-node trace")
            print(
                "cuda",
                n,
                row["median_ms"],
                row["peak_bytes"],
                count,
                row["matched_ids"],
                sep=",",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print("backend,prompt,median_ms,peak_bytes,launches,matched_ids", flush=True)
    (metal if sys.platform == "darwin" else cuda)(args.path)
