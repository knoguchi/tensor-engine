"""Run focused ABBA controls from the candidate root with #244 binaries."""

import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import qwen

root = Path.cwd()
old = Path(sys.argv[1]).resolve()
mac = sys.platform == "darwin"
gpu = "metal" if mac else "cuda"
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    ["order", "revision", "device", "workload", "size", "phase", "median_ms"]
)
reference = {}


def record(case, size, phase, ns):
    writer.writerow([order, label, device, case, size, phase, median(ns) / 1e6])
    sys.stdout.flush()


def verify(case, size, predictions):
    key = (device, case, size)
    for prediction in predictions:
        if reference.setdefault(key, prediction) != prediction:
            raise ValueError(key)


def model(binary, *args):
    return subprocess.check_output(
        [release / "examples" / binary, *args], text=True
    ).splitlines()


def simulations():
    # Relink identical drivers to each archive without touching the saved data.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in (
            "examples/lbm",
            "examples/weather",
            "benchmarks/performance/cross-platform",
        ):
            shutil.copytree(
                root / name, work / name, ignore=shutil.ignore_patterns("*.so", "v0.*")
            )
        (work / "tensor-engine").symlink_to(root / "tensor-engine")
        (work / "target/long").mkdir(parents=True)
        (work / "target/release").symlink_to(release)
        for name in ("initial.bin", "initial.npz", "sampled.te"):
            shutil.copy(root / "target/long" / name, work / "target/long")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import simulations as s; s.measure(1,1)",
                "measure",
                device,
            ],
            cwd=work / "benchmarks/performance/cross-platform",
            env=dict(os.environ, TE_LONG="1"),
            check=True,
            stdout=sys.stderr,
        )
        with (work / f"target/long/black-{device}.csv").open() as stream:
            for r in csv.DictReader(stream):
                record(r["case"], r["steps"], "trajectory", [float(r["ms"]) * 1e6])


def qwen_control(n):
    ids = " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16))
    lines = model(
        "qwen4",
        os.environ["WIDE"],
        ids,
        "--ids",
        "--bench",
        str(n),
        "3" if device == "cpu" else "6",
        "--device",
        device,
    )
    runs = list(qwen(lines))
    verify("qwen", n, [r[3] for r in runs])
    for i, phase in enumerate(("prefill", "decode"), 1):
        record("qwen", n, phase, [r[i] for r in runs[1:]])


def granite(size):
    if device == "cpu":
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
            lines = subprocess.check_output(
                [release / "examples/stress_granite", device, str(size)],
                stdin=exporter.stdout,
                text=True,
            ).splitlines()
            if exporter.wait():
                raise RuntimeError("weight export failed")
    else:
        lines = model("stress_granite", device, str(size))
    rows = list(csv.reader(lines))
    if len(rows) != (3 if device == "cpu" else 6):
        raise ValueError("incomplete Granite run")
    verify("granite", size, [r[3] for r in rows])
    for i, phase in enumerate(("prefill", "decode"), 1):
        record("granite", size, phase, [int(r[i]) for r in rows[1:]])


mode = sys.argv[2] if len(sys.argv) > 2 else "standard"
if mode not in ("standard", "qwen", "granite", "both-qwen"):
    raise ValueError(mode)
sequence = (old, root) if mode == "granite" else (old, root, root, old)
for order, tree in enumerate(sequence, 1):
    label = "candidate" if tree == root else "baseline"
    release = tree / "target/release"
    if mode == "granite":
        device = "cpu"
        granite(128)
    elif mode in ("qwen", "both-qwen"):
        for device in ((gpu,) if mode == "qwen" else ("cpu", gpu)):
            for size in (32, 128):
                qwen_control(size)
    else:
        for device in ("cpu", gpu):
            qwen_control(128)
            if device == "metal":
                for size in (128, 4096):
                    granite(size)
            if not mac:
                simulations()
