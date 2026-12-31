"""Run the Linux release matrix, keeping raw samples and environment together."""

import argparse
import csv
import datetime
import gzip
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("direct", "pipeline", "int8", "regression")
SHAPES = [(3, 128, 128), (96, 1024, 1024), (768, 1024, 1024),
          (96, 4096, 1024), (96, 1024, 4096), (96, 2048, 2048)]


def cases(profile):
    if profile in ("int8", "int8-pipeline", "q8"):
        for rows, k, n in SHAPES:
            yield profile, rows, k, n, 1
        return
    if profile == "large":
        yield "stream", 3, 16384, 1024, 272
        return
    for rows, k, n in SHAPES[:1] if profile == "smoke" else SHAPES:
        for kind in KINDS:
            yield kind, rows, k, n, 1
    yield "stream", 3, 128, 128, 4


def capture(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def optional(*cmd):
    try:
        return capture(*cmd)
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(mode):
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name")) if platform.machine() == "x86_64" else platform.machine()
    gpu = None
    if mode == "all":
        gpu = capture("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                      "--format=csv,noheader")
    workspace = json.loads(capture("cargo", "metadata", "--no-deps", "--format-version", "1"))
    version = next(p["version"] for p in workspace["packages"] if p["name"] == "tensor-engine")
    return {
        "version": version, "revision": capture("git", "rev-parse", "HEAD"),
        "dirty": bool(capture("git", "status", "--porcelain")),
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cpu": cpu, "gpu": gpu, "platform": platform.platform(), "rustc": capture("rustc", "-V"),
        "nvcc": optional(os.getenv("NVCC", "nvcc"), "--version") or
                optional("/usr/local/cuda/bin/nvcc", "--version"),
        "env": {k: os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")},
    }


def read_samples(text):
    samples = []
    for row in csv.DictReader(io.StringIO(text)):
        phase = row.pop("phase", None)
        sample = {k: float(v) if k == "max_abs_error" else int(v) for k, v in row.items()}
        if phase is not None:
            sample["phase"] = phase
        if sample["elapsed_ns"] <= 0:
            raise ValueError("invalid timer")
        samples.append(sample)
    if not samples:
        raise ValueError("empty benchmark")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["smoke", "release", "int8", "int8-pipeline", "q8", "large", "budget", "residency"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup", type=int)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("run on Linux with the CUDA backend")
    if args.output.exists():
        parser.error("choose a new output file")
    budget = args.profile in ("budget", "residency")
    if budget and (args.cpu_only or args.repeats is not None or args.warmup is not None):
        parser.error(f"{args.profile} has fixed sampling and requires CUDA")
    warmup, repeats = {"smoke": (1, 3), "large": (1, 5)}.get(args.profile, (5, 31))
    if args.repeats is not None:
        repeats = args.repeats
    if args.warmup is not None:
        warmup = args.warmup
    if repeats < 1 or warmup < 0:
        parser.error("use positive repeats and nonnegative warmup")
    mode = "cpu" if args.cpu_only else "all"
    metadata = environment(mode)
    metadata.update(profile=args.profile, warmup=warmup, repeats=repeats, mode=mode)
    report = {"schema": 1, "metadata": metadata, "samples": []}
    example = "budget" if budget else "performance"
    command = ["cargo", "run", "--quiet", "--locked", "--release", "-p", "tensor-engine-cuda",
               "--example", example, "--"]
    if budget:
        if args.profile == "residency":
            command.append("--residency")
        report["samples"] = [dict(kind=args.profile, **s) for s in read_samples(capture(*command))]
    else:
        for kind, rows, k, width, tiles in cases(args.profile):
            print(kind, rows, k, width, tiles, file=sys.stderr)
            samples = read_samples(capture(*command, kind, *map(str, (rows, k, width, tiles, warmup, repeats)), mode))
            for sample in samples:
                sample.update(kind=kind, rows=rows, k=k, width=width, tiles=tiles)
            report["samples"].extend(samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gzip.open if args.output.suffix == ".gz" else open
    with writer(args.output, "xt") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
