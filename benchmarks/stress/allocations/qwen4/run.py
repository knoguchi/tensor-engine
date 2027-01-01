"""Trace CUDA pool growth, measure wall time and verify fixed Qwen4 prompts."""

import csv
import hashlib
import os
import runpy
import sqlite3
import subprocess
import sys
from pathlib import Path
from statistics import median

STRESS = Path(__file__).resolve().parents[2]
WIDE = Path("wide")
ENV = dict(os.environ, TE_QWEN4_BF16_MIB="0", TE_QWEN4_TRACE_POOL="1")
PIN = "benchmarks/performance/on-black"


def command(n, repeats):
    return [
        PIN,
        "target/release/examples/qwen4",
        WIDE,
        " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16)),
        "--ids",
        "--bench",
        str(n),
        str(repeats),
        "--device",
        "cuda",
        "--device-mib",
        "512",
        "--cuda-replay",
    ]


def trace(dest, n, repeats):
    stem = dest / f"qwen-{n}-{repeats}"
    subprocess.run(
        [
            "nsys",
            "profile",
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--export=sqlite",
            "-o",
            stem,
            *command(n, repeats),
        ],
        env=ENV,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    with sqlite3.connect(stem.with_suffix(".sqlite")) as db:
        return db.execute("""
            SELECT s.value, count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME a
            JOIN StringIds s ON a.nameId=s.id
            WHERE s.value LIKE '%alloc%' OR s.value LIKE '%free%'
            GROUP BY s.value ORDER BY s.value
        """).fetchall()


def collect(dest):
    with (WIDE / "test.safetensors").open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f"
        ):
            raise ValueError("Expected Wide fixture")
    with (STRESS / "bindings/models/qwen4.csv").open() as f:
        references = {
            int(row["prompt"]): row["predictions"] for row in csv.DictReader(f)
        }
    memory_trial = runpy.run_path(str(STRESS / "replay/monitor.py"))["memory_trial"]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "trials.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "prompt",
                "round",
                "run",
                "prefill_ns",
                "decode_ns",
                "allocations",
                "reuses",
                "reserved_bytes",
                "idle_bytes",
                "peak_pool_bytes",
                "process_peak_bytes",
                "samples",
                "matched_ids",
            ]
        )
        for n in (32, 128):
            cmd = command(n, 6)
            times = []
            for rnd in range(n // 16 + 1):
                if rnd == 0:
                    out, err, peak, samples = memory_trial(cmd, ENV)
                else:
                    p = subprocess.run(
                        cmd, env=ENV, text=True, capture_output=True, check=True
                    )
                    out, err, peak, samples = p.stdout, p.stderr, "", ""
                data = out.splitlines()
                pools = [
                    list(map(int, s.split()[1:]))
                    for s in err.splitlines()
                    if s.startswith("pool ")
                ]
                if len(data) != 102 or len(pools) != 6:
                    raise ValueError(err)
                prev = [0, 0]
                for i, stats in enumerate(pools):
                    ns, ids = zip(*(s.split() for s in data[i * 17 : (i + 1) * 17]))
                    if " ".join(ids) != references[n]:
                        raise ValueError((n, rnd, i))
                    pp, tg = int(ns[0]), sum(map(int, ns[1:]))
                    if i and rnd:
                        times.append(pp + tg)
                    writer.writerow(
                        [
                            n,
                            rnd,
                            i,
                            pp,
                            tg,
                            stats[0] - prev[0],
                            stats[1] - prev[1],
                            *stats[2:],
                            peak,
                            samples,
                            len(ids),
                        ]
                    )
                    prev = stats[:2]
                if rnd == 0:
                    print(n, pools, peak, flush=True)
            print(n, median(times) / 1e6, flush=True)
    with (dest / "driver.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["prompt", "sequences", "api", "calls"])
        for n in (32, 128):
            for repeats in (1, 6):
                rows = trace(dest, n, repeats)
                if not rows:
                    raise ValueError("No CUDA allocation trace")
                for name, num in rows:
                    writer.writerow([n, repeats, name, num])


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
