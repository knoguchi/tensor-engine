"""Paired Metal measurements with the standard fixed continuations."""

import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

STRESS = Path(__file__).resolve().parents[2]
BIN = Path("target/release/examples").resolve()
EXPORT = Path("tensor-engine-llm/examples/granite/export.py").resolve()
CASES = {"granite": (128, 4096), "qwen": (32, 128)}
FIELDS = ["allocations", "peak_bytes", "builds", "hits", "slot_hits"]


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected model at {path}")


def reference():
    with (STRESS / "baseline/predictions.csv").open() as f:
        return {
            (r["case"], int(r["prompt"])): r["ids"]
            for r in csv.DictReader(f)
            if r["device"] == "mac-metal"
        }


def timed(cmd, mode, **kwargs):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TE_")}
    env.update(TE_METAL_BINDINGS=str(mode), TE_METAL_BINDING_TRACE="1")
    p = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        env=env,
        text=True,
        capture_output=True,
        check=False,
        **kwargs,
    )
    if p.returncode:
        raise RuntimeError(p.stderr)
    return p


def granite(n, mode, gguf):
    # Stream packed weights to Metal to avoid a second 1.4 GB file.
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "model"
        exporter = [sys.executable, EXPORT, gguf, root, "--q8"]
        subprocess.run([*exporter, "--metadata-only"], check=True)
        (root / "weights.bin").symlink_to("/dev/stdin")
        with subprocess.Popen([*exporter, "--stdout"], stdout=subprocess.PIPE) as q:
            try:
                p = timed(
                    [BIN / "stress_granite", "metal", str(n)],
                    mode,
                    cwd=d,
                    stdin=q.stdout,
                )
            finally:
                q.stdout.close()
            q.wait()
            if q.returncode:
                raise RuntimeError("Granite weight export failed")
    stats = [
        dict(re.findall(r"(\w+)=(\d+)", line))
        for line in p.stderr.splitlines()
        if line.startswith("buffer_bytes=")
    ]
    if len(stats) != 6:
        raise RuntimeError(p.stderr)
    counts = {(s["allocations"], s["buffer_bytes"]) for s in stats}
    ((alloc, peak),) = counts
    return p, [alloc, peak, "", "", ""], list(csv.reader(p.stdout.splitlines()))


def qwen(n, mode, wide):
    ids = " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16))
    p = timed(
        [
            BIN / "qwen4",
            wide,
            ids,
            "--ids",
            "--device",
            "metal",
            "--bench",
            str(n),
            "6",
        ],
        mode,
    )
    lines = [s for s in p.stderr.splitlines() if s.startswith("metal_bindings,")]
    if len(lines) != 1:
        raise RuntimeError(p.stderr)
    counters = dict(re.findall(r"(\w+)=(\d+)", lines[0]))
    rows = []
    steps = p.stdout.splitlines()
    if len(steps) != 6 * 17:
        raise RuntimeError("Expected 6 sequences of 17 predictions")
    for run in range(6):
        times, preds = zip(*(s.split() for s in steps[17 * run : 17 * (run + 1)]))
        rows.append((run, times[0], sum(map(int, times[1:])), " ".join(preds)))
    return p, [counters[k] for k in FIELDS], rows


def collect(path, model, fixture, rounds):
    refs = reference()
    if model == "granite":
        verify(
            fixture, "087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8"
        )
    else:
        verify(
            fixture / "test.safetensors",
            "9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f",
        )
    benchmark = granite if model == "granite" else qwen
    with path.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "prompt",
                "bindings",
                "round",
                "run",
                "prefill_ns",
                "decode_ns",
                *FIELDS,
                "process_peak_bytes",
                "matched_ids",
            ]
        )
        for i in range(rounds):
            for j, n in enumerate(CASES[model]):
                for mode in (0, 1) if (i + j) % 2 == 0 else (1, 0):
                    p, counts, rows = benchmark(n, mode, fixture)
                    peak = re.search(r"(\d+)\s+peak memory footprint", p.stderr)
                    if not peak:
                        raise RuntimeError(p.stderr)
                    for expected, (run, pp, tg, ids) in zip(
                        range(6), rows, strict=True
                    ):
                        if int(run) != expected or ids != refs[model, n]:
                            raise ValueError((model, n, mode, run, ids))
                        writer.writerow(
                            [
                                n,
                                mode,
                                i,
                                run,
                                pp,
                                tg,
                                *counts,
                                peak[1],
                                len(ids.split()),
                            ]
                        )
                    f.flush()
                    print(model, n, i, mode, counts, peak[1], flush=True)


def report(path, model):
    with path.open() as f:
        records = list(csv.DictReader(f))
    for n in CASES[model]:
        times = []
        for mode in range(2):
            rows = [
                r
                for r in records
                if int(r["prompt"]) == n
                and int(r["bindings"]) == mode
                and int(r["run"])
            ]
            ms = median(
                (int(r["prefill_ns"]) + int(r["decode_ns"])) / 1e6 for r in rows
            )
            print(
                model,
                n,
                mode,
                f"{ms:.4f}",
                {
                    k: max(int(r[k]) for r in rows)
                    for k in [*FIELDS, "process_peak_bytes"]
                    if rows[0][k]
                },
            )
            times.append(ms)
        print(f"{100 * (times[1] / times[0] - 1):+.2f}%")
    print("IDs checked", sum(int(r["matched_ids"]) for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--wide", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    for model, fixture, rounds in [("granite", args.gguf, 1), ("qwen", args.wide, 4)]:
        path = args.dest / (model + ".csv")
        if args.report_only:
            report(path, model)
        elif fixture:
            collect(path, model, fixture.resolve(), rounds)
            report(path, model)
