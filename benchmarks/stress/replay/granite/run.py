"""Run Granite on black from the repository root and verify every launch."""

import argparse
import csv
import os
import re
import runpy
import subprocess
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("target/granite230/raw"))
    parser.add_argument("--reuse", action="store_true", help="reuse saved timings")
    parser.add_argument("--memory", action="store_true", help="sample NVML separately")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    with (HERE / "../../baseline/predictions.csv").open() as f:
        expected = {
            int(r["prompt"]): r["ids"]
            for r in csv.DictReader(f)
            if r["case"] == "granite" and r["device"] == "black-direct"
        }
    fields = ["peak_bytes", "captures", "replays", "invalidations"]
    rows, peaks = [], []
    for n in (128, 4096):
        for mode in ["direct", "adaptive", "cuda"]:
            stem = args.raw / f"{n}-{mode}"
            command = [
                "benchmarks/performance/on-black",
                "target/release/examples/stress_granite",
                mode,
                str(n),
            ]
            if not args.reuse:
                with (
                    stem.with_suffix(".out").open("w") as out,
                    stem.with_suffix(".err").open("w") as err,
                ):
                    subprocess.run(command, check=True, stdout=out, stderr=err)
            err = stem.with_suffix(".err").read_text()
            prepare = int(re.search(r"prepare_ns=(\d+)", err).group(1))
            counters = [
                dict(re.findall(r"(\w+)=(\d+)", line))
                for line in err.splitlines()
                if line.startswith("peak_bytes=")
            ]
            with stem.with_suffix(".out").open() as f:
                trials = list(csv.reader(f))
            assert len(trials) == len(counters) == 6
            for i, (run, pp, tg, ids) in enumerate(trials):
                assert int(run) == i and ids == expected[n]
                assert len(ids.split()) == 129
                stats = [int(counters[i][k]) for k in fields]
                assert (
                    stats[1:]
                    == {
                        "direct": [0, 0, 0],
                        "cuda": [2, 129 * (i + 1) - 2, 0],
                        "adaptive": [1, 126, 0] if not i else [2, 129 * (i + 1) - 4, 0],
                    }[mode]
                )
                rows.append(
                    [
                        n,
                        mode,
                        i,
                        prepare,
                        int(pp),
                        int(tg),
                        int(pp) + int(tg),
                        *stats,
                        129,
                    ]
                )
            print(n, mode, [median(col) for col in list(zip(*rows[-5:]))[4:7]])
            if args.memory:
                sample = runpy.run_path(str(HERE / "../monitor.py"))["memory_trial"]
                output, _, peak, count = sample(command, os.environ)
                assert [r[-1] for r in csv.reader(output.splitlines())] == [
                    expected[n]
                ] * 6
                peaks.append([n, mode, peak, count])
    with (args.output / "trials.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "prompt",
                "mode",
                "run",
                "prepare_ns",
                "prefill_ns",
                "decode_ns",
                "total_ns",
                *fields,
                "matched_ids",
            ]
        )
        writer.writerows(rows)
    if peaks:
        with (args.output / "memory.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["prompt", "mode", "sampled_process_peak_bytes", "samples"])
            writer.writerows(peaks)


if __name__ == "__main__":
    main()
