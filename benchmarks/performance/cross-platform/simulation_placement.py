"""Count executed operations in an isolated, untimed replay of TE_LONG=1."""

import csv
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[2]
out = root / "target/long"


def inject(path, anchor, before):
    text = path.read_text()
    if text.count(anchor) != 1:
        raise ValueError(f"review placement probe for {path} at {anchor}")
    path.write_text(text.replace(anchor, before + "\n" + anchor))


def instrument(src):
    # Count at execution, after graph pruning and fusion. Turning on the
    # runtime profiler would itself change plan reuse and synchronization.
    cpu = src / "lib.rs"
    inject(cpu, "let mut state = State::new(", "let mut host_ops = 0usize;")
    inject(cpu, "for operand in plan.reads(id, node) {", "host_ops += 1;")
    inject(cpu, "state.finish(&plan, outputs)", 'eprintln!("TECOUNT {host_ops} 0 0");')
    device = src / "device.rs"
    inject(device, "let mut scheduled = schedule.", "let mut counts = [0usize; 3];")
    inject(
        device,
        "if let (Some(start), Some(profile)) = (start, &mut self.profile)",
        """assert_eq!(shared_cpu_rows, 0);
        counts[usize::from(on_device)] += 1;
        counts[2] += usize::from(on_device && fused.is_some());""",
    )
    inject(
        device,
        "let mut copies = hold(Space::Device, 0);",
        'eprintln!("TECOUNT {} {} {}", counts[0], counts[1], counts[2]);',
    )


def replay(tmp):
    for name in ["Cargo.lock", "Cargo.toml"]:
        shutil.copy(root / name, tmp)
    for crate in root.glob("tensor-engine*"):
        if (crate / "Cargo.toml").exists():
            shutil.copytree(crate, tmp / crate.name)
    for name in ["weather", "lbm"]:
        shutil.copytree(
            root / "examples" / name,
            tmp / "examples" / name,
            ignore=shutil.ignore_patterns("*.so", "__pycache__"),
        )
    instrument(tmp / "tensor-engine-runtime/src")
    mac = sys.platform == "darwin"
    host, gpu = ("mac", "metal") if mac else ("black", "cuda")
    env = dict(os.environ, TE_LONG="1", CARGO_TARGET_DIR=str(tmp / "target"))
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "-p",
            "tensor-engine",
            "--features",
            gpu,
        ],
        cwd=tmp,
        check=True,
        env=env,
    )
    work = tmp / "target/long"
    work.mkdir()
    for name in ["initial.npz", "initial.bin", "sampled.te"]:
        shutil.copy(out / name, work)
    driver = tmp / here.relative_to(root)
    driver.mkdir(parents=True)
    shutil.copy(here / "simulations.py", driver)
    with (out / f"{host}-placement.csv").open("w") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(
            [
                "backend",
                "stage",
                "calls",
                "cpu_per_call",
                "gpu_per_call",
                "of_gpu_fused",
            ]
        )
        for device in ("cpu", gpu):
            label = f"{host}-{device}"
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import simulations as s; s.measure(1,1)",
                    "measure",
                    device,
                ],
                check=False,
                cwd=driver,
                env=env,
                text=True,
                stderr=subprocess.PIPE,
            )
            if result.returncode:
                raise RuntimeError(result.stderr[-2000:])
            events = [
                tuple(map(int, line.split()[1:]))
                for line in result.stderr.splitlines()
                if line.startswith("TECOUNT ")
            ]
            # Wind warm-up and trial, followed by RK1, RK2, RK3 and physics.
            if len(events) != 2 * 4096 + 4 * 2400:
                raise ValueError(f"{label} unexpected graph count {len(events)}")
            stages = {"wind": events[4096:8192]}
            for i, name in enumerate(["rk1", "rk2", "rk3", "physics"]):
                stages[name] = events[8192 + i :: 4]
            for stage, calls in stages.items():
                for counts, n in Counter(calls).items():
                    if not sum(counts[:2]) or bool(counts[1]) != (device == gpu):
                        raise ValueError((label, stage, counts))
                    writer.writerow([label, stage, n, *counts])
            if not filecmp.cmp(
                work / f"{label}.bin", out / f"{label}.bin", shallow=False
            ):
                raise ValueError(f"{label} wind changed under instrumentation")
            with (
                np.load(work / f"{label}.npz") as x,
                np.load(out / f"{label}.npz") as y,
            ):
                if set(x.files) != set(y.files) or any(
                    not np.array_equal(x[k], y[k]) for k in y
                ):
                    raise ValueError(f"{label} weather changed under instrumentation")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        replay(Path(directory))
