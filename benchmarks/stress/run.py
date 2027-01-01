"""Collect raw trials on one host. Run from the workspace root."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

MAC = sys.platform == "darwin"
HOST, GPU = ("mac", "metal") if MAC else ("black", "cuda")
BIN = Path("target/release/examples")
OUT = Path("target/stress")
SIM = Path("benchmarks/performance/cross-platform/simulations.py")


def run(name, cmd, *, trace=False, stdin=None, long_run=False):
    env = os.environ.copy()
    env.pop("TE_METAL_TIMELINE", None)
    env.pop("TE_LONG", None)
    if long_run:
        env["TE_LONG"] = "1"
        name += "-long"
    if trace:
        name += "-trace"
        if MAC:
            env["TE_METAL_TIMELINE"] = "1"
        else:
            cmd = [
                "nsys",
                "profile",
                "-t",
                "cuda",
                "--cuda-graph-trace=node",
                "--sample=none",
                "--cpuctxsw=none",
                "--export=sqlite",
                "-o",
                OUT / name,
                *cmd,
            ]
    if not MAC:
        cmd = ["benchmarks/performance/on-black", *cmd]
    print(name, flush=True)
    with (
        (OUT / (name + ".out")).open("w") as out,
        (OUT / (name + ".log")).open("w") as err,
    ):
        subprocess.run(cmd, stdin=stdin, stdout=out, stderr=err, env=env, check=True)


def qwen(device, wide, trace):
    for n in (32, 128):
        ids = " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16))
        run(
            f"{HOST}-{device}-qwen-{n}",
            [
                BIN / "qwen4",
                wide,
                ids,
                "--ids",
                "--bench",
                str(n),
                "3" if trace or device == "cpu" else "6",
                "--device",
                device,
            ],
            trace=trace,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["qwen", "sim", "granite", "stages"])
    parser.add_argument("device", choices=["cpu", GPU])
    parser.add_argument("--trace", action="store_true")
    parser.add_argument(
        "--long", action="store_true", help="long simulation trajectories"
    )
    parser.add_argument("--wide", default="target/qwen4/wide")
    args = parser.parse_args()
    if args.long and args.case != "sim":
        parser.error("--long applies only to sim")
    if args.trace and args.device == "cpu":
        parser.error("use a GPU for tracing")
    if args.trace and args.case == "sim":
        parser.error("use stages --trace to keep application checkpoints intact")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.case == "qwen":
        qwen(args.device, args.wide, args.trace)
    elif args.case == "granite":
        if args.device == "cpu":
            # Pipe the F32 expansion to the portable reader without storing it.
            with subprocess.Popen(
                [
                    sys.executable,
                    "tensor-engine-llm/examples/granite/export.py",
                    os.environ["GRANITE_GGUF"],
                    "model",
                    "--stdout",
                ],
                stdout=subprocess.PIPE,
            ) as exporter:
                run(
                    f"{HOST}-cpu-granite-128",
                    [BIN / "stress_granite", "cpu", "128"],
                    stdin=exporter.stdout,
                )
                if exporter.wait():
                    raise RuntimeError("Granite export failed")
        else:
            for n in (128, 4096):
                for mode in ["direct", GPU] if not MAC else [GPU]:
                    run(
                        f"{HOST}-{mode}-granite-{n}",
                        [BIN / "stress_granite", mode, str(n)],
                        trace=args.trace,
                    )
    elif args.case == "stages":
        run(
            f"{HOST}-{args.device}-stages",
            [sys.executable, Path(__file__).with_name("stages.py"), args.device],
            trace=args.trace,
        )
    elif args.case == "sim":
        run(
            f"{HOST}-{args.device}-sim",
            [sys.executable, SIM, "measure", args.device],
            long_run=args.long or os.environ.get("TE_LONG") == "1",
            trace=args.trace,
        )
