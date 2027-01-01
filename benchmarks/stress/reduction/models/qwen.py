"""Count actual GPU kernel dispatches for six fixed Qwen4 Wide sequences."""

import argparse
import csv
import os
import re
import runpy
import sqlite3
import subprocess
import sys
from pathlib import Path

STRESS = Path(__file__).resolve().parents[2]
METAL = sys.platform == "darwin"


def cuda_launches(path, cmd, env):
    subprocess.run(
        [
            "nsys",
            "profile",
            "--cuda-graph-trace=node",
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--export=sqlite",
            "-o",
            path,
            *cmd,
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    with sqlite3.connect(
        f"{path.with_suffix('.sqlite').resolve().as_uri()}?mode=ro", uri=True
    ) as db:
        return db.execute("""SELECT count(*),sum(instr(s.value, 'expression_post_')>0)
                  FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName""").fetchone()


def run(dest, mode, wide, exe):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("TE_"):
            env.pop(k)
    if mode == "off":
        env["TE_DISABLE_REDUCTION_FUSION"] = "1"
    env.update(
        TE_METAL_BINDINGS="1",
        TE_METAL_BINDING_TRACE="1",
        TE_QWEN4_BF16_MIB="0",
        TE_QWEN4_TRACE_POOL="1",
    )
    backend = "metal" if METAL else "cuda"
    metal = runpy.run_path(str(STRESS / "metal-bindings/models/run.py"))
    metal["verify"](
        wide / "test.safetensors",
        "9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f",
    )
    refs = metal["reference"]()
    if not METAL:
        with (STRESS / "bindings/models/qwen4.csv").open() as f:
            refs.update(
                {
                    ("qwen", int(row["prompt"])): row["predictions"]
                    for row in csv.DictReader(f)
                }
            )
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / f"{backend}-{mode}.csv").open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "backend",
                "mode",
                "prompt",
                "round",
                "run",
                "prefill_ns",
                "decode_ns",
                "peak_bytes",
                "launches",
                "post",
                "mps_products",
                "matched_ids",
            ]
        )
        for n in [32, 128]:
            ids = " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16))
            cmd = [exe, wide, ids, "--ids", "--bench", str(n), "6", "--device", backend]
            if not METAL:
                cmd = [
                    "benchmarks/performance/on-black",
                    *cmd,
                    "--device-mib",
                    "512",
                    "--cuda-replay",
                ]
                launches, post = cuda_launches(dest / f"{mode}-{n}", cmd, env)
                mps = 0
            for rnd in range(4 if METAL else n // 16):
                p = subprocess.run(
                    cmd, env=env, text=True, capture_output=True, check=False
                )
                if p.returncode:
                    raise RuntimeError(p.stderr)
                if METAL:
                    (stats,) = [
                        dict(re.findall(r"(\w+)=(\d+)", s))
                        for s in p.stderr.splitlines()
                        if s.startswith("metal_bindings,")
                    ]
                    launches, post, mps = [
                        int(stats[k])
                        for k in ["dispatches", "reduction_dispatches", "mps_products"]
                    ]
                pools = [
                    int(s.split()[-1])
                    for s in p.stderr.splitlines()
                    if s.startswith("pool ")
                ]
                steps = p.stdout.splitlines()
                if (
                    len(steps) != 102
                    or len(pools) != 6
                    or not launches
                    or (mode == "off" and post)
                ):
                    raise ValueError(p.stderr)
                for i in range(6):
                    ns, pred = zip(*(s.split() for s in steps[i * 17 : (i + 1) * 17]))
                    if " ".join(pred) != refs["qwen", n]:
                        raise ValueError((n, i, pred))
                    w.writerow(
                        [
                            backend,
                            mode,
                            n,
                            rnd,
                            i,
                            ns[0],
                            sum(map(int, ns[1:])),
                            pools[i],
                            launches,
                            post,
                            mps,
                            len(pred),
                        ]
                    )
                f.flush()
            print(backend, mode, n, launches, post, mps, max(pools), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("mode", choices=["off", "on"])
    parser.add_argument("--wide", type=Path, default=Path("wide"))
    parser.add_argument(
        "--exe", type=Path, default=Path("target/release/examples/qwen4")
    )
    args = parser.parse_args()
    run(args.dest, args.mode, args.wide, args.exe)
