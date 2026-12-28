"""Compare the Granite example with CPU or CUDA libllama on the same token stream."""
import argparse
import gzip
import hashlib
import json
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
import re
import shlex
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXAMPLE = ROOT / "tensor-engine-llm/examples/granite"
EXPORT = EXAMPLE / "export.py"


def capture(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def summarize(text, prompt, decode, repeats):
    rows = [tuple(map(int, line.split())) for line in text.splitlines()]
    width = decode + 1
    if len(rows) != repeats * width or any(ns <= 0 or token < 0 for ns, token in rows):
        raise ValueError("invalid or incomplete benchmark output")
    runs = [rows[i:i + width] for i in range(0, len(rows), width)]
    predictions = [[token for _, token in run] for run in runs]
    if any(ids != predictions[0] for ids in predictions):
        raise ValueError("non-deterministic top-1 predictions across repetitions")
    prefill = [run[0][0] for run in runs]
    steps = [[ns for ns, _ in run[1:]] for run in runs]
    latencies = sorted(ns / 1e6 for run in steps for ns in run)
    return {
        "prefill_tok_s": median(prompt * 1e9 / ns for ns in prefill),
        "decode_tok_s": median(decode * 1e9 / sum(run) for run in steps),
        "first_token_ms": median(prefill) / 1e6,
        "decode_p50_ms": median(latencies),
        "decode_p95_ms": latencies[math.ceil(len(latencies) * 0.95) - 1],
        "top1": predictions[0],
        "prefill_ns": prefill,
        "decode_ns": steps,
    }


def compare(results):
    engine = results["engine"]
    for name, ref in results.items():
        if name == "engine":
            continue
        ref["top1_mismatches"] = [
            i for i, (a, b) in enumerate(zip(engine["top1"], ref["top1"], strict=True))
            if a != b
        ]
    return {key: engine[key] / results["f32"][key]
            for key in ("prefill_tok_s", "decode_tok_s")}


def references(report, meta):
    """Reuse only CPU and llama.cpp controls from a matching full run."""
    source = report["metadata"]
    if source["dirty"] or "reference_revision" in source:
        raise ValueError("use a clean full run for reference measurements")
    for key in ("sha256", "tokens", "prompt", "decode", "repeats", "warmups",
                "threads", "kv", "cpu", "gpu", "cuda_mib", "llama_backend", "llama", "ggml"):
        if source[key] != meta[key]:
            raise ValueError(f"reference mismatch for {key}")
    return {name: report["results"][name] for name in ("engine", "f32", "native")}


def engine_results(text, budgets, prompt, decode, repeats, *, cuda_only=False):
    rows = text.splitlines()
    count = repeats * (decode + 1)
    series = budgets if cuda_only else [0, *budgets]
    if len(rows) != count * len(series):
        raise ValueError("unexpected sample count")
    results = {}
    for i, mib in enumerate(series):
        samples = [row.split() for row in rows[i * count:(i + 1) * count]]
        columns = {len(row) for row in samples}
        if columns not in ({3}, {5}):
            raise ValueError("unexpected sample columns")
        result = summarize("\n".join(f"{row[0]} {row[1]}" for row in samples),
                           prompt, decode, repeats)
        cached = [int(row[2]) for row in samples]
        if min(cached) < 0 or max(cached) > mib * 1024**2:
            raise ValueError("resident bytes outside budget")
        result["cached_bytes"] = cached
        if mib and columns == {5}:
            events = [tuple(map(int, row[3:])) for row in samples]
            if any(ev not in ((0, 0), (0, 1), (1, 1)) for ev in events):
                raise ValueError("invalid CUDA graph counters")
            result["graph_captures"] = sum(capture for capture, _ in events)
            result["graph_launches"] = sum(launch for _, launch in events)
        results[f"gpu-{mib}MiB" if mib else "engine"] = result
    return results


def offloaded_layers(log):
    match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if not match or match[1] != match[2] or int(match[1]) == 0:
        raise RuntimeError("could not verify full CUDA offload")
    return int(match[1])


def measure(model, ids, prompt, repeats, work, binary, budgets, profile, controls, q8=False, q81=False):
    args = list(map(str, [repeats, prompt, *ids]))
    export = [sys.executable, EXPORT, model, work]
    if q8:
        export.append("--q8")
    subprocess.run([*export, "--metadata-only"], check=True)
    print("Measuring Tensor Engine", "Q8_0" if q8 else "F32", file=sys.stderr)
    env = os.environ.copy()
    env.pop("GRANITE_Q81", None)
    if q81:
        env["GRANITE_Q81"] = "1"
    env.pop("GRANITE_CUDA_MIB", None)
    env.pop("GRANITE_PROFILE", None)
    env.pop("GRANITE_CUDA_ONLY", None)
    if controls:
        env["GRANITE_CUDA_ONLY"] = "1"
    if profile:
        env["GRANITE_PROFILE"] = str(profile)
    if budgets:
        env["GRANITE_CUDA_MIB"] = ",".join(map(str, budgets))
    with subprocess.Popen([*export, "--stdout"], stdout=subprocess.PIPE) as weights:
        try:
            output = subprocess.check_output(
                [binary, "--benchmark", work, *args], stdin=weights.stdout, text=True, env=env
            )
        finally:
            weights.stdout.close()
        if weights.wait():
            raise RuntimeError("weight export failed")
    decode = len(ids) - prompt
    results = engine_results(output, budgets, prompt, decode, repeats, cuda_only=bool(controls))
    if controls:
        return {**controls, **results}
    for mode in ("f32", "native"):
        print("Measuring llama.cpp", mode, file=sys.stderr)
        backend = "cuda-" + mode if budgets else mode
        proc = subprocess.run([work / "llama", model, backend, *args], capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-2000:])
        results[mode] = summarize(proc.stdout, prompt, decode, repeats)
        if budgets:
            results[mode]["offloaded_layers"] = offloaded_layers(proc.stderr)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--cuda-mib", nargs="+", type=int, default=[],
                        help="run these device budgets plus CPU and full CUDA llama.cpp")
    parser.add_argument("--reuse-reference", type=Path,
                        help="measure only Tensor Engine CUDA, reusing CPU and llama.cpp from a full report")
    parser.add_argument("--q81", action="store_true", help="quantize Q8_0 matrix inputs to Q8_1")
    parser.add_argument("--q8", action="store_true", help="keep GGUF Q8_0 weights packed on CUDA")
    parser.add_argument("--profile", type=Path, help="new per-node CSV for separate CPU and CUDA passes")
    parser.add_argument("--llama-build", type=Path, help="local llama.cpp CMake build directory")
    parser.add_argument("--prompt", type=int, default=128)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tokens", type=Path, default=HERE / "tokens.txt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cuda_mib and (sys.platform != "linux" or min(args.cuda_mib) <= 0 or
                          len(set(args.cuda_mib)) != len(args.cuda_mib)):
        parser.error("CUDA requires Linux and distinct positive MiB budgets")
    if args.q81:
        args.q8 = True
    if args.q8 and (not args.reuse_reference or args.profile):
        parser.error("--q8 requires --reuse-reference and does not support --profile")
    if args.profile and (not args.cuda_mib or args.profile.exists() or
                         args.profile.resolve() == args.output.resolve() or not args.profile.parent.is_dir()):
        parser.error("use --cuda-mib and a separate new profile path in an existing directory")
    if args.llama_build:
        build = args.llama_build.resolve()
        source = Path(next(line.split("=", 1)[1] for line in (build / "CMakeCache.txt").read_text().splitlines()
                           if line.startswith("CMAKE_HOME_DIRECTORY:")))
        flags = [f"-I{source}/include", f"-I{source}/ggml/include", f"-L{build}/bin",
                 f"-Wl,-rpath,{build}/bin", "-lllama", "-lggml", "-lggml-base"]
        versions = {"llama": capture("git", "-C", source, "rev-parse", "HEAD"),
                    "ggml": (build / "bin/libggml.so").resolve().name}
    else:
        flags = shlex.split(capture("pkg-config", "--cflags", "--libs", "llama", "ggml"))
        versions = {name: capture("pkg-config", "--modversion", name) for name in ("llama", "ggml")}
    if min(args.prompt, args.decode, args.repeats) < 1:
        parser.error("lengths and repeats must be positive")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("choose a new report path in an existing directory")
    ids = list(map(int, args.tokens.read_text().split()))[:args.prompt + args.decode]
    if len(ids) != args.prompt + args.decode or min(ids) < 0:
        parser.error("supply enough non-negative token IDs")
    os.environ.update(VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    from gguf import GGUFReader, GGMLQuantizationType

    reader = GGUFReader(args.model)
    arch = reader.get_field("general.architecture")
    if not arch or arch.contents() != "granitemoe":
        parser.error("expected a Granite MoE GGUF")
    if any(t.name == "output.weight" for t in reader.tensors):
        parser.error("the example requires tied embeddings")
    types = {t.tensor_type for t in reader.tensors}
    if not types <= {GGMLQuantizationType.F32, GGMLQuantizationType.Q8_0}:
        parser.error("only F32 and Q8_0 tensors are supported")
    if len(ids) > reader.get_field("granitemoe.context_length").contents():
        parser.error("input exceeds the model context length")
    if max(ids) >= reader.get_field("granitemoe.vocab_size").contents():
        parser.error("input token outside vocabulary")
    meta = {
        "model": args.model.name, "sha256": digest(args.model),
        "source_types": sorted(t.name for t in types),
        "revision": capture("git", "rev-parse", "HEAD"),
        "dirty": bool(capture("git", "status", "--porcelain")),
        "platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(), "gguf": version("gguf"), "numpy": version("numpy"),
        "rustc": capture("rustc", "-V"), "cxx": capture("c++", "--version").splitlines()[0],
        **versions,
        "prompt": args.prompt, "decode": args.decode, "repeats": args.repeats,
        "tokens": ids, "threads": 1, "kv": "f32", "warmups": 1,
    }
    if args.q81:
        meta["gpu_activations"] = "Q8_1"
    features = []
    if args.cuda_mib:
        features = ["--features", "cuda"]
        meta.update(gpu_weights="Q8_0" if args.q8 else "F32", cuda_mib=args.cuda_mib, llama_backend="cuda",
                    gpu=capture("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                "--format=csv,noheader"))
    if sys.platform == "linux":
        meta["cpu"] = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                            if line.startswith("model name")), meta["cpu"])
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True)
        if cpu.returncode == 0:
            meta["cpu"] = cpu.stdout.strip()
    controls = None
    if args.reuse_reference:
        if not args.cuda_mib:
            parser.error("--reuse-reference requires --cuda-mib")
        reader = gzip.open if args.reuse_reference.suffix == ".gz" else open
        with reader(args.reuse_reference, "rt") as stream:
            previous = json.load(stream)
        try:
            controls = references(previous, meta)
        except (KeyError, ValueError) as exc:
            parser.error(f"invalid reference report: {exc}")
        meta["reference_revision"] = previous["metadata"]["revision"]
        print("Reusing CPU and llama.cpp from", meta["reference_revision"], file=sys.stderr)
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "tensor-engine-llm",
                    "--example", "granite", *features], cwd=ROOT, check=True)
    workspace = json.loads(capture("cargo", "metadata", "--no-deps", "--format-version", "1"))
    target = Path(workspace["target_directory"])
    with tempfile.TemporaryDirectory(dir=target) as directory:
        work = Path(directory)
        if not controls:
            subprocess.run(["c++", "-std=c++17", "-O3", HERE / "llama.cpp", *flags,
                            "-o", work / "llama"], check=True)
        results = measure(args.model, ids, args.prompt, args.repeats, work,
                          target / "release/examples/granite", args.cuda_mib, args.profile, controls, args.q8, args.q81)
    report = {"metadata": meta, "engine_over_llama_f32": compare(results), "results": results}
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    for name, result in results.items():
        if controls and name in controls:
            continue
        print(f"{name:8} prefill {result['prefill_tok_s']:7.2f} tok/s  "
              f"decode {result['decode_tok_s']:7.2f} tok/s  "
              f"p95 {result['decode_p95_ms']:6.2f} ms  "
              f"top-1 differences {len(result.get('top1_mismatches', []))}")


if __name__ == "__main__":
    main()
