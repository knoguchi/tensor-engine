"""Run only the current adaptive/replay binaries and compare saved #230 samples."""

import argparse
import csv
import hashlib
import os
import re
import runpy
import subprocess
from pathlib import Path
from statistics import median

STRESS = Path(__file__).resolve().parents[2]
OLD = STRESS / "replay"
EXAMPLES = Path("target/release/examples")
COUNTERS = ("captures", "replays", "invalidations")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Wrong model at {path}")


def granite(dest):
    verify(
        Path("model/weights.bin"),
        "647eb0fb183483e336d008983916dbc9723555e80009fcac8a43731157802670",
    )
    refs = {
        int(r["prompt"]): r["ids"]
        for r in rows(STRESS / "baseline/predictions.csv")
        if r["case"] == "granite" and r["device"] == "black-direct"
    }
    memory_trial = runpy.run_path(str(OLD / "monitor.py"))["memory_trial"]
    with (dest / "granite.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "prompt",
                "run",
                "prepare_ns",
                "prefill_ns",
                "decode_ns",
                "peak_bytes",
                *COUNTERS,
                "process_peak_bytes",
                "samples",
                "matched_ids",
            ]
        )
        for n in (128, 4096):
            command = [
                "benchmarks/performance/on-black",
                EXAMPLES / "stress_granite",
                "adaptive",
                str(n),
            ]
            timed = subprocess.run(command, text=True, capture_output=True, check=True)
            out, _, peak, samples = memory_trial(command, os.environ)
            expected = [refs[n]] * 6
            if [r[-1] for r in csv.reader(out.splitlines())] != expected:
                raise ValueError("Granite memory trial predictions changed")
            prep = int(re.search(r"prepare_ns=(\d+)", timed.stderr)[1])
            stats = [
                dict(re.findall(r"(\w+)=(\d+)", line))
                for line in timed.stderr.splitlines()
                if line.startswith("peak_bytes=")
            ]
            for i, row, counts in zip(
                range(6), csv.reader(timed.stdout.splitlines()), stats, strict=True
            ):
                run, pp, tg, ids = row
                if int(run) != i or ids != refs[n] or len(ids.split()) != 129:
                    raise ValueError((n, run, "Granite prediction mismatch"))
                writer.writerow(
                    [
                        n,
                        run,
                        prep,
                        pp,
                        tg,
                        counts["peak_bytes"],
                        *(counts[key] for key in COUNTERS),
                        peak,
                        samples,
                        129,
                    ]
                )


def qwen(args):
    verify(
        args.wide / "test.safetensors",
        "9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f",
    )
    args.binary = EXAMPLES / "qwen4"
    trials = runpy.run_path(str(OLD / "qwen4/run.py"))["trials"]
    refs = rows(STRESS / "qwen-cuda/fast.csv")
    with (args.dest / "qwen4.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(rows(OLD / "qwen4/trials.csv")[0].keys())
        for n in (32, 128):
            (ref,) = {
                r["predictions"]
                for r in refs
                if int(r["prompt"]) == n and r["bf16_mib"] == "0"
            }
            for rnd in range(n // 16 + 1):
                for row in trials(args, n, True, ref, rnd == 0):
                    writer.writerow([n, "replay", rnd, *row])


def summarize(dest, model, n, path):
    is_qwen = model == "qwen4"
    mode = "replay" if is_qwen else "adaptive"
    data = [
        r for r in rows(path) if r.get("mode", mode) == mode and int(r["prompt"]) == n
    ]
    peak_key = "peak_pool_bytes" if is_qwen else "peak_bytes"
    if is_qwen:
        timed = [r for r in data if int(r["round"])]
        by_process = {
            tuple(
                sum(int(r[k]) for r in timed if int(r["round"]) == rnd)
                for k in COUNTERS
            )
            for rnd in range(1, n // 16 + 1)
        }
        (counts,) = by_process
        peak = int(data[0]["process_peak_bytes"])
    else:
        timed = data
        counts = tuple(int(data[-1][k]) for k in COUNTERS)
        if path.parent == dest:
            peak = int(data[0]["process_peak_bytes"])
        else:
            (peak,) = (
                int(r["sampled_process_peak_bytes"])
                for r in rows(OLD / "granite/memory.csv")
                if r["mode"] == mode and int(r["prompt"]) == n
            )
    warm = [r for r in timed if int(r["run"])]
    if len(warm) != (5 * (n // 16) if is_qwen else 5) or not counts[1]:
        raise ValueError("Missing warm runs or CUDA graph replays")
    pp = [int(r["prefill_ns"]) for r in warm]
    tg = [int(r["decode_16_ns" if is_qwen else "decode_ns"]) for r in warm]
    total = median(a + b for a, b in zip(pp, tg, strict=True))
    return [
        median(pp),
        median(tg),
        total,
        *counts,
        max(int(r[peak_key]) for r in timed),
        peak,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--wide", type=Path, default=Path("wide"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        args.dest.mkdir(parents=True, exist_ok=True)
        os.environ["TE_BLACK_CPU"] = "8"
        granite(args.dest)
        qwen(args)
    for model, sizes in [("granite", (128, 4096)), ("qwen4", (32, 128))]:
        for n in sizes:
            old = summarize(args.dest, model, n, OLD / model / "trials.csv")
            new = summarize(args.dest, model, n, args.dest / f"{model}.csv")
            print(model, n, old, new, f"{(new[2] / old[2] - 1) * 100:+.2f}%")


if __name__ == "__main__":
    main()
