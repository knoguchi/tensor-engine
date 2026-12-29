"""Measure Granite CUDA at fixed prompt lengths or display a saved sweep."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from run import HERE, ROOT, EXPORT, capture, digest, engine_results, offloaded_layers, summarize

LENGTHS = (128, 512, 1024, 2048, 4096)
MODES = ("engine", "native", "flash")
DECODE, REPEATS, BUDGET = 128, 5, 6144


def tokens(prompt):
    seed = list(map(int, (HERE / "tokens.txt").read_text().split()))
    count = prompt + DECODE
    return (seed * ((count + len(seed) - 1) // len(seed)))[:count]


def parse_sample(prompt, mode, text, log):
    if mode == "engine":
        result = engine_results(text, [BUDGET], prompt, DECODE, REPEATS, cuda_only=True)
        return result[f"gpu-{BUDGET}MiB"]
    if mode not in ("native", "flash"):
        raise ValueError("unknown benchmark mode")
    enabled = mode == "flash"
    state = "enabled" if enabled else "disabled"
    if not re.search(rf"flash_attn\s*= {state}\b", log) or ("FLASH_ATTN_EXT" in log) != enabled:
        raise ValueError("Flash Attention mode mismatch")
    if not all(re.search(rf"\b{key}\s*= {prompt}\b", log) for key in ("n_batch", "n_ubatch")):
        raise ValueError("prompt batch mismatch")
    if "K (f32)" not in log or "V (f32)" not in log:
        raise ValueError("expected F32 KV")
    return dict(summarize(text, prompt, DECODE, REPEATS),
                offloaded_layers=offloaded_layers(log), flash_attention=enabled)


def display(report):
    for phase in ("prefill", "decode"):
        print(f"\n{phase} tok/s")
        print("| Prompt | Tensor Engine | llama.cpp FA off | llama.cpp FA on |")
        print("| ---: | ---: | ---: | ---: |")
        for n in LENGTHS:
            row = report["samples"][str(n)]
            rates = [row[m][phase + "_tok_s"] for m in MODES]
            print(f"| {n} | " + " | ".join(f"{v:.2f}" for v in rates) + " |")


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def save(path, report):
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(report, indent=2).encode(), mtime=0))


def validate_controls(previous, meta):
    for key in ("sha256", "tokens", "decode", "repeats", "warmups", "threads", "kv",
                "llama", "driver_sha256", "gpu"):
        if previous["metadata"][key] != meta[key]:
            raise ValueError(f"incompatible llama.cpp controls: {key}")
    for prompt in LENGTHS:
        for mode in ("native", "flash"):
            sample = previous["samples"][str(prompt)][mode]
            if (sample["flash_attention"] != (mode == "flash") or
                    sample["offloaded_layers"] != 25 or len(sample["prefill_ns"]) != REPEATS or
                    len(sample["decode_ns"]) != REPEATS or
                    any(len(run) != DECODE for run in sample["decode_ns"])):
                raise ValueError(f"incomplete or mislabeled control: {prompt} {mode}")


def fused_sample(prompt, output):
    # Preserve the standard deterministic check for ordinary sweeps. Validate
    # each fixed-token pass separately and retain every prediction for atomics.
    lines = output.splitlines()
    width = DECODE + 1
    if len(lines) != width * REPEATS:
        raise ValueError("incomplete fused benchmark")
    runs = [engine_results("\n".join(lines[i:i + width]), [BUDGET], prompt, DECODE, 1,
                           cuda_only=True)[f"gpu-{BUDGET}MiB"]
            for i in range(0, len(lines), width)]
    from statistics import median
    return dict(runs=runs, **{key: median(r[key] for r in runs)
                              for key in ("prefill_tok_s", "decode_tok_s")})


def measure(model, build, work, previous, fused_down=False, ordered_down=False):
    source = Path(next(line.split("=", 1)[1] for line in (build / "CMakeCache.txt").read_text().splitlines()
                       if line.startswith("CMAKE_HOME_DIRECTORY:")))
    meta = dict(model=model.name, sha256=digest(model), tokens=tokens(max(LENGTHS)),
                decode=DECODE, repeats=REPEATS, warmups=1, threads=1, kv="f32",
                cuda_mib=BUDGET, gpu_weights="Q8_0", gpu_activations="Q8_1",
                revision=capture("git", "rev-parse", "HEAD"),
                dirty=bool(capture("git", "status", "--porcelain")),
                llama=capture("git", "-C", source, "rev-parse", "HEAD"),
                driver_sha256=digest(HERE / "llama.cpp"),
                gpu=capture("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader"))
    if fused_down:
        meta["fused_down"] = True
    meta["down"] = "fused" if fused_down else "ordered" if ordered_down else "auto"
    if previous is not None:
        validate_controls(previous, meta)
    else:
        subprocess.run(["c++", "-std=c++17", "-O3", HERE / "llama.cpp",
                        f"-I{source}/include", f"-I{source}/ggml/include", f"-L{build}/bin",
                        f"-Wl,-rpath,{build}/bin", "-lllama", "-lggml", "-lggml-base",
                        "-o", work / "llama"], check=True)
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "tensor-engine-llm",
                    "--example", "granite", "--features", "cuda"], cwd=ROOT, check=True)
    target = Path(json.loads(capture("cargo", "metadata", "--no-deps", "--format-version", "1"))["target_directory"])
    packed = work / "packed"
    subprocess.run([sys.executable, EXPORT, model, packed, "--q8"], check=True)
    samples = {}
    for prompt in LENGTHS:
        args = list(map(str, [REPEATS, prompt, *tokens(prompt)]))
        row = samples[str(prompt)] = {}
        env = dict(os.environ, GRANITE_Q81="1", GRANITE_CUDA_ONLY="1", GRANITE_CUDA_MIB=str(BUDGET))
        env.pop("GRANITE_FUSED_DOWN", None)
        env.pop("GRANITE_ORDERED_DOWN", None)
        if ordered_down:
            env["GRANITE_ORDERED_DOWN"] = "1"
        if fused_down:
            env["GRANITE_FUSED_DOWN"] = "1"
        with (packed / "weights.bin").open("rb") as weights:
            output = subprocess.check_output(
                [target / "release/examples/granite", "--benchmark", packed, *args],
                stdin=weights, text=True, env=env)
        # Auto can use atomics, so retain all five predictions per position.
        row["engine"] = (parse_sample(prompt, "engine", output, "") if ordered_down
                         else fused_sample(prompt, output))
        for mode in ("native", "flash"):
            if previous is not None:
                row[mode] = previous["samples"][str(prompt)][mode].copy()
                row[mode].setdefault("reused_from", previous["metadata"]["revision"])
                continue
            fmt = "cuda-native-flash" if mode == "flash" else "cuda-native"
            proc = subprocess.run([work / "llama", model, fmt, *args], capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr[-2000:])
            row[mode] = parse_sample(prompt, mode, proc.stdout, proc.stderr)
    return dict(metadata=meta, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    down = parser.add_mutually_exclusive_group()
    down.add_argument("--fused-down", action="store_true")
    down.add_argument("--ordered-down", action="store_true")
    parser.add_argument("--show", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--llama-build", type=Path)
    parser.add_argument("--reuse-llama", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.show:
        display(read(args.show))
    else:
        if not (args.model and args.llama_build and args.output) or args.output.exists():
            parser.error("provide --model, --llama-build and a new --output path")
        os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        with tempfile.TemporaryDirectory() as tmp:
            report = measure(args.model.resolve(), args.llama_build.resolve(), Path(tmp),
                             read(args.reuse_llama) if args.reuse_llama else None, args.fused_down, args.ordered_down)
        save(args.output, report)
        display(report)
