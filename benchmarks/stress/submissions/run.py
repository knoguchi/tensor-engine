"""Compare baseline and cross-submission fusion with PTX specialization off."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import runpy
import shutil
import sqlite3
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
PTX = runpy.run_path(str(ROOT / "benchmarks/stress/ptx/run.py"))
TRIALS = PTX["TRIALS"]
CASES = {"prefill": 128, "decode16": 16, "wind": 256}


def trace_binaries(work):
    # Only separate profiling binaries have NVTX calls. Keep the release
    # binaries and the source files used for timing untouched.
    marker = work / "marker.o"
    subprocess.run(
        ["cc", "-I/usr/local/cuda/include", "-xc", "-fPIC", "-c", "-o", marker, "-"],
        input="""#include <nvtx3/nvToolsExt.h>
void mark_begin(const char*s){nvtxRangePushA(s);}
void mark_end(void){nvtxRangePop();}
""", text=True, check=True,
    )
    examples = ROOT / "tensor-engine-llm/examples"
    with tempfile.TemporaryDirectory(dir=examples, prefix="trace_qwen_") as temp:
        source = (examples / "qwen4/main.rs").read_text()
        source += """
unsafe extern "C" {
    fn mark_begin(s: *const std::ffi::c_char);
    fn mark_end();
}
"""
        for name, call in [("prefill", "prefill_greedy(&input[..prompt])"),
                           ("decode16", "step_greedy(id)")]:
            anchor = f"let next = model.{call}?;"
            if source.count(anchor) != 1:
                raise ValueError(anchor)
            source = source.replace(
                anchor, f'unsafe {{ mark_begin(c"{name}".as_ptr()); }} {anchor} unsafe {{ mark_end(); }}'
            )
        (Path(temp) / "main.rs").write_text(source)
        example = Path(temp).name
        subprocess.run([
            "cargo", "rustc", "--release", "--locked", "--offline", "-p", "tensor-engine-llm",
            "--features", "qwen4,cuda", "--example", example, "--", "-C", f"link-arg={marker}",
        ], cwd=ROOT, check=True)
        shutil.copy2(ROOT / "target/release/examples" / example, work / "trace_qwen4")
    source = (work / "wind.c").read_text()
    anchor = "CHECK(te_model_run(model, inputs, 1, &out, 1, NULL, NULL, &err));"
    if source.count(anchor) != 1:
        raise ValueError(anchor)
    (work / "trace.c").write_text(
        '#include <nvtx3/nvToolsExt.h>\n' +
        source.replace(anchor, f'nvtxRangePushA("wind"); {anchor} nvtxRangePop();')
    )
    subprocess.run([
        "cc", "-O2", "-DSTEPS=256", "-DINTERVAL=8", f"-DTRIALS={TRIALS-1}",
        "-I/usr/local/cuda/include", "-I", ROOT / "tensor-engine/include", work / "trace.c",
        ROOT / "target/release/libtensor_engine.a", "-ldl", "-lpthread", "-lm",
        "-o", work / "trace_wind",
    ], check=True)


def count(path, name, mode, writer):
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        phases = db.execute("""
            SELECT start, end, text FROM NVTX_EVENTS
            WHERE text IN ('prefill','decode16','wind') AND end IS NOT NULL ORDER BY start
        """).fetchall()
        sequence = ["wind"] if name == "wind" else ["prefill"] + ["decode16"] * 16
        if [r[2] for r in phases] != sequence * TRIALS:
            raise ValueError(f"incomplete NVTX ranges in {path}")
        # Correlate by CPU launch time. A kernel may finish after the scope.
        times = [r[0] for r in db.execute("""
            SELECT a.start FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME a ON k.correlationId=a.correlationId
            ORDER BY a.start
        """)]
        if len(times) != db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]:
            raise ValueError(f"unmatched CUDA launches in {path}")
        from bisect import bisect_left
        for index, (start, end, label) in enumerate(phases):
            trial, step = divmod(index, len(sequence))
            launches = bisect_left(times, end) - bisect_left(times, start)
            if launches <= 0:
                raise ValueError((path, label, index))
            writer.writerow([label, mode, trial, step, launches])


def execute(cmd, work, mode, cache, trace=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TE_")}
    env.update(TE_QWEN4_BF16_MIB="96", TE_PTX="0", TE_SUBMISSION_FUSION=str(mode),
               CUDA_CACHE_PATH=str(cache), CUDA_CACHE_DISABLE="0")
    if trace:
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
               "--cuda-graph-trace=node", "-f", "true", "--export=sqlite", "-o", trace,
               work / f"trace_{trace.stem.split('-')[0]}", *cmd[1:]]
    result = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout.splitlines()


def measure(wide, out, work, rounds, profile_only):
    import numpy as np

    if hashlib.sha256((wide / "test.safetensors").read_bytes()).hexdigest() != PTX["WIDE_SHA"]:
        raise ValueError("expected the Wide safetensors fixture")
    PTX["wind_fixture"](work)
    out.mkdir(parents=True, exist_ok=True)
    ids = " ".join(str((4 + 17 * i) % 8191) for i in range(144))
    qwen = [ROOT / "target/release/examples/qwen4", wide, ids, "--ids", "--bench",
            "128", str(TRIALS), "--device", "cuda", "--device-mib", "512"]
    wind = [work / "wind", "cuda", "8"]
    commands = {"qwen4": qwen, "wind": wind}
    if not profile_only:
        reference = None
        predictions = None
        with (out / "trials.csv").open("w") as times, (out / "checks.csv").open("w") as checks:
            t = csv.writer(times, lineterminator="\n")
            c = csv.writer(checks, lineterminator="\n")
            t.writerow(["case", "round", "fusion", "trial", "elapsed_ns", "predictions"])
            c.writerow(["round", "fusion", "checkpoint", "max_abs", "sha256"])
            for name, cmd in commands.items():
                caches = [work / f"{name}-{mode}" for mode in (0, 1)]
                for cache in caches:
                    cache.mkdir()
                for rnd in range(rounds):
                    for mode in (rnd % 2, 1 - rnd % 2):
                        lines = execute(cmd, work, mode, caches[mode])
                        if name == "qwen4":
                            pairs = [tuple(map(int, s.split())) for s in lines]
                            if len(pairs) != TRIALS * 17:
                                raise ValueError("incomplete Wide run")
                            for i in range(TRIALS):
                                ns, pred = zip(*pairs[i * 17:(i+1) * 17])
                                predictions = predictions or pred
                                if pred != predictions:
                                    raise ValueError((rnd, mode, i, pred, predictions))
                                t.writerow(["prefill", rnd, mode, i, ns[0], " ".join(map(str, pred))])
                                t.writerow(["decode16", rnd, mode, i, sum(ns[1:]), ""])
                        else:
                            if len(lines) != TRIALS:
                                raise ValueError("incomplete wind run")
                            for i, row in enumerate(csv.reader(lines)):
                                if row[:3] != ["cuda", "8", str(i)] or int(row[5]) <= 0:
                                    raise ValueError(row)
                                t.writerow(["wind", rnd, mode, i, round(float(row[3]) * 1e6), ""])
                            for src in ("cold.bin", "warm.bin"):
                                a = np.fromfile(work / src, "<f4").reshape(32, 9, 96, 256)
                                if reference is None:
                                    reference = a
                                error = float(np.max(np.abs(a - reference)))
                                if not 0 <= error <= 1e-5:
                                    raise ValueError((rnd, mode, src, error))
                                c.writerow([rnd, mode, src, error, hashlib.sha256(a).hexdigest()])
                        times.flush()
                        checks.flush()
                        print(name, rnd, mode, flush=True)
    trace_binaries(work)
    with (out / "kernels.csv").open("w") as kernels:
        writer = csv.writer(kernels, lineterminator="\n")
        writer.writerow(["case", "fusion", "trial", "step", "launches"])
        for name, cmd in commands.items():
            for mode in (0, 1):
                trace = out / f"{name}-{mode}"
                (work / trace.name).mkdir(exist_ok=True)
                execute(cmd, work, mode, work / trace.name, trace)
                count(trace.with_suffix(".sqlite"), name, mode, writer)
                print("profiled", trace, flush=True)


def report(out):
    with (out / "trials.csv").open() as f:
        trials = list(csv.DictReader(f))
    with (out / "checks.csv").open() as f:
        checks = list(csv.DictReader(f))
    with (out / "kernels.csv").open() as f:
        kernels = list(csv.DictReader(f))
    rounds = len(checks) // 4
    if rounds < 2 or any(not 0 <= float(c["max_abs"]) <= 1e-5 for c in checks):
        raise ValueError("incomplete or inconsistent wind run")
    expected = {(case, str(r), mode, str(t)) for case in CASES
                for r in range(rounds) for mode in "01" for t in range(TRIALS)}
    observed = {(r["case"], r["round"], r["fusion"], r["trial"]) for r in trials}
    if observed != expected or len(trials) != len(expected):
        raise ValueError("incomplete trial matrix")
    preds = {r["predictions"] for r in trials if r["case"] == "prefill"}
    if len(preds) != 1 or len(next(iter(preds)).split()) != 17:
        raise ValueError("inconsistent predictions")
    for case, size in CASES.items():
        for mode in "01":
            rows = [r for r in trials if r["case"] == case and r["fusion"] == mode]
            warm = median(int(r["elapsed_ns"]) for r in rows if r["trial"] != "0") / 1e6
            counts = []
            for i in range(TRIALS):
                entries = [k for k in kernels if k["case"] == case and k["fusion"] == mode
                           and int(k["trial"]) == i]
                if len(entries) != (16 if case == "decode16" else 1):
                    raise ValueError("incomplete kernel counts")
                counts.append(sum(int(k["launches"]) for k in entries))
            print(case, mode, "warm_ms", warm, "tok/s" if case != "wind" else "steps/s",
                  round(1000 * size / warm, 1), "kernel counts", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("wide", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=ROOT / "target/submissions258")
    parser.add_argument("--rounds", type=int, default=4, choices=range(2, 17))
    args = parser.parse_args()
    if args.wide:
        with tempfile.TemporaryDirectory() as tmp:
            measure(args.wide.resolve(), args.out.resolve(), Path(tmp), args.rounds, args.profile_only)
    report(args.out)
