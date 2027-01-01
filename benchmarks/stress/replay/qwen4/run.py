"""Compare direct and replay on black. Run from the repository root."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

if __package__:
    from ..monitor import memory_trial
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from monitor import memory_trial


def trials(args, n, replay, reference, measure):
    command = [
        "benchmarks/performance/on-black",
        args.binary.resolve(),
        args.wide,
        " ".join(str((4 + 17 * i) % 8191) for i in range(n + 16)),
        "--ids",
        "--bench",
        str(n),
        "6",
        "--device",
        "cuda",
        "--device-mib",
        "512",
    ]
    if replay:
        command.append("--cuda-replay")
    env = dict(os.environ, TE_QWEN4_BF16_MIB="0", TE_QWEN4_TRACE_REGIONS="1")
    if measure:
        out, err, peak, samples = memory_trial(command, env)
    else:
        run = subprocess.run(
            command, text=True, capture_output=True, env=env, check=False
        )
        if run.returncode:
            raise RuntimeError(run.stderr)
        out, err = run.stdout, run.stderr
        peak = samples = ""
    rows = [line.split() for line in out.splitlines()]
    stats = [
        list(map(int, line.split()[1:]))
        for line in err.splitlines()
        if line.startswith("regions ")
    ]
    if len(rows) != 6 * 17 or len(stats) != 6:
        raise ValueError(err)
    prev = [0] * 5
    for i, s in enumerate(stats):
        ns, ids = zip(*rows[i * 17 : (i + 1) * 17])
        if " ".join(ids) != reference:
            raise ValueError((n, replay, i, ids, reference))
        delta = [x - y for x, y in zip(s[:5], prev, strict=True)]
        prev = s[:5]
        yield [
            i,
            int(ns[0]),
            sum(map(int, ns[1:])),
            *delta,
            s[5],
            peak,
            samples,
            reference,
        ]
    if not replay and any(prev[:3]):
        raise ValueError("unexpected direct graph capture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wide", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--binary", type=Path, default=Path("target/release/examples/qwen4")
    )
    args = parser.parse_args()
    with (args.wide / "test.safetensors").open("rb") as weights:
        if (
            hashlib.file_digest(weights, "sha256").hexdigest()
            != "9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f"
        ):
            raise ValueError("expected the Wide fixture")
    with Path("benchmarks/stress/qwen-cuda/fast.csv").open() as saved:
        references = list(csv.DictReader(saved))
    with args.output.open("x") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "prompt",
                "mode",
                "round",
                "run",
                "prefill_ns",
                "decode_16_ns",
                "captures",
                "replays",
                "invalidations",
                "plan_hits",
                "submissions",
                "peak_pool_bytes",
                "process_peak_bytes",
                "process_samples",
                "predictions",
            ]
        )
        for n in (32, 128):
            (reference,) = {
                r["predictions"] for r in references if int(r["prompt"]) == n
            }
            warm = {False: [], True: []}
            for rnd in range(n // 16 + 1):
                for replay in [True, False] if rnd % 2 else [False, True]:
                    for row in trials(args, n, replay, reference, rnd == 0):
                        writer.writerow(
                            [n, "replay" if replay else "direct", rnd, *row]
                        )
                        if rnd and row[0]:
                            warm[replay].append(row)
                output.flush()
            for mode, rows in warm.items():
                if mode and not any(row[4] for row in rows):
                    raise ValueError("no warm replays")
                print(n, "replay" if mode else "direct", len(rows), "warm runs")
                print("median total ms", median(r[1] + r[2] for r in rows) / 1e6)
                print(
                    "median phase ns and counters",
                    [median(col) for col in zip(*(r[1:9] for r in rows))],
                )


if __name__ == "__main__":
    main()
