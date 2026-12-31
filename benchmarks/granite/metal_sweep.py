"""Compare Granite against llama.cpp on Apple silicon, reusing the #188 controls.

Run from the workspace root with a fresh working directory under target/.
"""
import csv
from pathlib import Path
import re
import subprocess
import sys

from run import HERE, EXPORT, digest, offloaded_layers, summarize

BASELINE = HERE.parent / "performance/cross-platform/metal-granite.csv"
MODEL_SHA = "087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8"
LENGTHS = (32, 128, 512, 1024, 2048, 4096)
MODES = ("cpu", "metal", "metal-native", "metal-native-flash")
TE = Path("target/release/examples/metal_granite")


def timed(work, mode, n, command, stdin=None):
    with (work / f"{mode}{n}.csv").open("w") as out, (work / f"{mode}{n}.time").open("w") as log:
        subprocess.run(["/usr/bin/time", "-l", *command], check=True,
                       stdin=stdin, stdout=out, stderr=log)


def measure(model, work):
    if digest(model) != MODEL_SHA:
        raise ValueError("GGUF does not match #188")
    work.mkdir(parents=True)
    brew = Path(subprocess.check_output(["brew", "--prefix"], text=True).strip())
    subprocess.run(["c++", "-O3", "-std=c++17", f"-I{brew}/include", HERE / "llama.cpp",
                    f"-L{brew}/lib", "-lllama", "-lggml", "-lggml-base", "-o", work / "llama"], check=True)
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "tensor-engine-llm",
                    "--features", "metal", "--example", "metal_granite"], check=True)
    export = ["uv", "run", "--with", "gguf", EXPORT, model, work]
    subprocess.run([*export, "--q8", "--metadata-only"], check=True)
    for n in LENGTHS[4:]:
        with subprocess.Popen([*export, "--stdout"], stdout=subprocess.PIPE) as weights:
            timed(work, "cpu", n, [TE, "cpu", work, str(n)], weights.stdout)
            if weights.wait():
                raise RuntimeError("Float32 export failed")
    metal_runs(model, work)


def metal_runs(model, work):
    # Keep one copy of the packed weights for both lengths.
    subprocess.run(["uv", "run", "--with", "gguf", EXPORT,
                    model, work, "--q8"], check=True)
    for n in LENGTHS[4:]:
        timed(work, "metal", n, [TE, "metal", work, str(n)])
    (work / "weights.bin").unlink()
    for n in LENGTHS:
        tokens = [str(100 + i * 17 % 4000) for i in range(n + 16)]
        for mode in MODES[2:]:
            timed(work, mode, n, [work / "llama", model, mode, "1", str(n), *tokens])
            result(work, mode, n)


def result(work, mode, n):
    log = (work / f"{mode}{n}.time").read_text()
    peak = int(re.search(r"(\d+)\s+peak memory footprint", log)[1])
    text = (work / f"{mode}{n}.csv").read_text()
    if mode in MODES[:2]:
        length, pp, tg, ids, _, _, _, buffers, _ = text.split(",")
        mib = f"{int(buffers) / 2**20:.2f}"
        if int(length) != n:
            raise ValueError("wrong prompt")
    else:
        flash = "enabled" if mode.endswith("-flash") else "disabled"
        if offloaded_layers(log) != 25 or not re.search(
                rf"flash_attn\s*=\s*{flash}", log):
            raise ValueError(f"check offload and Flash Attention in {mode}{n}.time")
        if ("FLASH_ATTN_EXT" in log) != mode.endswith("-flash"):
            raise ValueError("Flash Attention graph mismatch")
        if "K (f32)" not in log or "V (f32)" not in log or "MTL0 (Apple M4 Pro)" not in log:
            raise ValueError("expected M4 Pro and Float32 KV")
        for key in ("n_batch", "n_ubatch"):
            if not re.search(rf"\b{key}\s*=\s*{n}\b", log):
                raise ValueError("unexpected batch size")
        sizes = [float(re.search(rf"{key} buffer size =\s*([0-9.]+) MiB", log)[1])
                 for key in ("MTL0_Mapped model", "MTL0 KV", "MTL0 compute")]
        mib = f"{sum(sizes):.2f}"
        sample = summarize(text, n, 16, 1)
        pp = f"{sample['prefill_tok_s']:.3f}"
        tg = f"{sample['decode_tok_s']:.3f}"
        ids = " ".join(map(str, sample["top1"]))
    return pp, tg, peak, ids, mib


def report(work):
    with BASELINE.open() as f:
        saved = {(r["backend"], int(r["prompt"])): (r["prefill_tok_s"], r["decode_tok_s"],
                 r["peak_footprint_bytes"], r["predictions"], f"{int(r['metal_buffer_bytes']) / 2**20:.2f}") for r in csv.DictReader(f)}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["backend", "prompt", "source", "prefill_tok_s", "decode_tok_s",
                     "peak_footprint_bytes", "matches_cpu", "predictions", "metal_buffers_mib"])
    for n in LENGTHS:
        for mode in MODES:
            key = mode, n
            cached = n <= 1024 and mode in MODES[:2]
            pp, tg, peak, ids, mib = saved[key] if cached else result(work, mode, n)
            seq = list(map(int, ids.split()))
            if len(seq) != 17 or min(float(pp), float(tg), int(peak)) <= 0:
                raise ValueError(key)
            if mode == "cpu":
                reference = seq
            matches = sum(a == b for a, b in zip(reference, seq, strict=True))
            writer.writerow([mode, n, 188 if cached else 189, pp, tg, peak, matches, ids, mib])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: metal_sweep.py MODEL.gguf|--report target/sweep")
    directory = Path(sys.argv[2])
    if sys.argv[1] != "--report":
        measure(Path(sys.argv[1]), directory)
    report(directory)
