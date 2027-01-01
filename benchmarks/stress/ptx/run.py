"""Pair interpreter and generated PTX on Qwen4 Wide and the D2Q9 cylinder."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]

STATS = "compiled hits misses failed compile_ns".split()
TRIALS = 6
WIDE_SHA = "9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f"


def wind_fixture(work):
    import numpy as np

    sys.path.insert(0, str(ROOT / "examples/lbm"))
    from lbm import graph, setup

    y, x = np.indices((96, 256))
    solid = (x - 48) ** 2 + (y - 48) ** 2 < 8**2
    with (work / "initial.bin").open("wb") as f:
        for a in setup(solid, 0.075):
            a.tofile(f)
    (work / "sampled.te").write_text(
        graph(solid.size, 1 / (0.5 + 3 * 0.075 * 16 / 100), steps=256, interval=8)
    )
    # Include trial zero, save its checkpoints too, then drop the global device
    # explicitly so the process emits its PTX cache statistics.
    source = (ROOT / "examples/lbm/bench_loop.c").read_text()
    for before, after in [
        ("if (trial) {", "{"),
        ("if (trial == TRIALS)", "if (!trial || trial == TRIALS)"),
        ('fopen("checkpoints.bin"', 'fopen(trial ? "warm.bin" : "cold.bin"'),
        ("te_model_release(model);", "te_model_release(model); CHECK(te_gpu_set_device(-1, &err));"),
    ]:
        if source.count(before) != 1:
            raise ValueError(f"bench_loop.c changed near {before!r}")
        source = source.replace(before, after)
    (work / "wind.c").write_text(source)
    subprocess.run([
        "cc", "-O2", "-DSTEPS=256", "-DINTERVAL=8", f"-DTRIALS={TRIALS-1}",
        "-I", ROOT / "tensor-engine/include", work / "wind.c",
        ROOT / "target/release/libtensor_engine.a", "-ldl", "-lpthread", "-lm",
        "-o", work / "wind",
    ], check=True)


def run(cmd, work, mode, cache):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TE_")}
    env.update(TE_QWEN4_BF16_MIB="96", TE_PTX=str(mode), TE_PTX_STATS="1",
               CUDA_CACHE_PATH=str(cache), CUDA_CACHE_DISABLE="0")
    result = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    stats = [list(map(int, line.split(",")[1:])) for line in result.stderr.splitlines()
             if line.startswith("ptx257,")]
    if not stats and not mode:
        stats = [[0] * len(STATS)]
    if not stats or any(len(s) != len(STATS) for s in stats):
        raise ValueError(f"unexpected PTX statistics: {result.stderr}")
    total = list(map(sum, zip(*stats)))
    return result.stdout.splitlines(), total


def measure(wide, out, work, rounds):
    import numpy as np

    if hashlib.sha256((wide / "test.safetensors").read_bytes()).hexdigest() != WIDE_SHA:
        raise ValueError("expected the Wide safetensors fixture")
    wind_fixture(work)
    out.mkdir(parents=True, exist_ok=True)
    ids = " ".join(str((4 + 17 * i) % 8191) for i in range(144))
    qwen = [ROOT / "target/release/examples/qwen4", wide, ids, "--ids", "--bench",
            "128", str(TRIALS), "--device", "cuda", "--device-mib", "512"]
    wind = [work / "wind", "cuda", "8"]
    reference = None
    predictions = None
    with (out / "trials.csv").open("w") as times, (out / "processes.csv").open("w") as metrics:
        t = csv.writer(times, lineterminator="\n")
        m = csv.writer(metrics, lineterminator="\n")
        t.writerow(["case", "round", "ptx", "trial", "elapsed_ns", "predictions"])
        m.writerow(["workload", "round", "ptx", *STATS, "cold_max_abs", "warm_max_abs", "warm_sha256"])
        for name, cmd in [("qwen4", qwen), ("wind", wind)]:
            # A fresh driver cache per workload and mode. Later rounds can reuse disk
            # entries, but only trials in one process can reuse loaded modules.
            caches = [work / f"{name}-driver-{mode}" for mode in (0, 1)]
            for cache in caches:
                cache.mkdir()
            for rnd in range(rounds):
                for mode in (rnd % 2, 1 - rnd % 2):
                    lines, stats = run(cmd, work, mode, caches[mode])
                    if stats[3] or (mode and not (stats[0] and stats[1])) or (not mode and any(stats)):
                        raise ValueError(f"invalid specialization counters: {stats}")
                    errors = ["", ""]
                    digest = ""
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
                        for i, src in enumerate(["cold.bin", "warm.bin"]):
                            a = np.fromfile(work / src, "<f4").reshape(32, 9, 96, 256)
                            if reference is None:
                                reference = a
                            if not np.isfinite(a).all():
                                raise ValueError("nonfinite checkpoint")
                            errors[i] = float(np.max(np.abs(a - reference)))
                            if errors[i] > 1e-5:
                                raise ValueError((rnd, mode, src, errors[i]))
                            digest = hashlib.sha256(a).hexdigest()
                    m.writerow([name, rnd, mode, *stats, *errors, digest])
                    times.flush()
                    metrics.flush()
                    print(name, rnd, mode, stats, errors, flush=True)


def report(out):
    with (out / "trials.csv").open() as f:
        trials = list(csv.DictReader(f))
    with (out / "processes.csv").open() as f:
        processes = list(csv.DictReader(f))
    if not processes or len(processes) % 4:
        raise ValueError("incomplete paired processes")
    rounds = range(len(processes) // 4)
    expected = {(case, str(r), mode, str(t)) for case in ("prefill", "decode16", "wind")
                for r in rounds for mode in "01" for t in range(TRIALS)}
    observed = {(r["case"], r["round"], r["ptx"], r["trial"]) for r in trials}
    if observed != expected or len(trials) != len(expected):
        raise ValueError("incomplete trial matrix")
    preds = {r["predictions"] for r in trials if r["case"] == "prefill"}
    if len(preds) != 1 or len(next(iter(preds)).split()) != 17:
        raise ValueError("inconsistent predictions")
    for entry in processes:
        if entry["workload"] == "wind" and not all(
                0 <= float(entry[k]) <= 1e-5 for k in ("cold_max_abs", "warm_max_abs")):
            raise ValueError(f"wind checkpoint mismatch: {entry}")
        compiled, hits, misses, failed, ns = (int(entry[k]) for k in STATS)
        if entry["ptx"] == "0" and any((compiled, hits, misses, failed, ns)):
            raise ValueError(f"baseline used generated PTX: {entry}")
        if entry["ptx"] == "1" and (not compiled or not hits or failed or compiled != misses):
            raise ValueError(f"expected successful PTX emission and reuse: {entry}")
    for case in ("prefill", "decode16", "wind"):
        for mode in "01":
            rows = [r for r in trials if r["case"] == case and r["ptx"] == mode]
            cold = int(rows[0]["elapsed_ns"]) / 1e6
            warm = median(int(r["elapsed_ns"]) for r in rows if r["trial"] != "0") / 1e6
            print(case, mode, "first_ms", cold, "warm_ms", warm,
                  "tok/s" if case != "wind" else "steps/s",
                  round(1000 * dict(prefill=128, decode16=16, wind=256)[case] / warm, 1))
    for name in ("qwen4", "wind"):
        rows = [r for r in processes if r["ptx"] == "1" and r["workload"] == name]
        print(name, "first compile_ms", int(rows[0]["compile_ns"]) / 1e6,
              "later compile_ms", median(int(r["compile_ns"]) for r in rows[1:]) / 1e6,
              "first cache", {k: rows[0][k] for k in STATS[:-1]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wide", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=ROOT / "target/ptx257")
    parser.add_argument("--rounds", type=int, default=4, choices=range(2, 17))
    args = parser.parse_args()
    if args.wide:
        with tempfile.TemporaryDirectory() as tmp:
            measure(args.wide.resolve(), args.out, Path(tmp), args.rounds)
    report(args.out)
