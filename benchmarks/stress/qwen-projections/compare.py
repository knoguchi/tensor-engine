"""Compare five Wide sessions per GPU with archived #263 measurements."""

import csv
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import qwen

BASE = HERE.parent / "v0.7.0"
RAW = Path("target/stress")


def read(name):
    with (BASE / name).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def controls(device, n, phase):
    if device == "black-cuda" and n == 128:
        return [
            float(r[phase + "_ms"])
            for r in read("idle/idle-pairs.csv")
            if r["revision"] == "candidate"
        ]
    data = (
        read("controls.csv")
        if device == "mac-metal"
        else read("idle/llms1.csv") + read("idle/llms2.csv")
    )
    return [
        float(r["median_ms"])
        for r in data
        if r["revision"] == "candidate"
        and r["device"] == device.split("-")[1]
        and r["workload"] == "qwen"
        and r["size"] == str(n)
        and r["phase"] == phase
    ]


def main():
    trials, summary = [], []
    for device in ["mac-metal", "black-cuda"]:
        for n in [32, 128]:
            expected = next(
                r["ids"]
                for r in read("idle/short/predictions.csv")
                if r["device"] == device
                and r["case"] == "qwen"
                and r["prompt"] == str(n)
            )
            times = {"prefill": [], "decode": []}
            for session in range(1, 6):
                path = RAW / f"r{session}" / f"{device}-qwen-{n}"
                log = path.with_suffix(".log").read_text()
                runs = list(qwen(path.with_suffix(".out").read_text().splitlines()))
                saved = int(re.search(r"products_saved: (\d+)", log)[1])
                if (
                    len(runs) != 6
                    or not saved
                    or any(ids != expected for _, _, _, ids in runs)
                ):
                    raise ValueError(
                        f"Invalid run, inactive batching or prediction mismatch at {path}"
                    )
                for run, pp, tg, ids in runs:
                    trials.append(
                        {
                            "device": device,
                            "prompt": n,
                            "session": session,
                            "run": run,
                            "prefill_ns": pp,
                            "decode16_ns": tg,
                            "session_products_saved": saved,
                            "ids": ids,
                        }
                    )
                for i, phase in enumerate(times, 1):
                    times[phase].append(median(r[i] for r in runs[1:]) / 1e6)
            for phase, ms in times.items():
                units = n if phase == "prefill" else 16
                short = next(
                    float(r["units_s"])
                    for r in read("idle/short/timings.csv")
                    if r["device"] == device
                    and r["case"] == "qwen"
                    and r["size"] == str(n)
                    and r["phase"] == phase
                )
                prev = controls(device, n, phase)
                old = units * 1000 / median(prev)
                new = units * 1000 / median(ms)
                summary.append(
                    {
                        "device": device,
                        "prompt": n,
                        "phase": phase,
                        "short263": short,
                        "control_sessions": len(prev),
                        "control263": round(old, 2),
                        "current": round(new, 2),
                        "vs_control_pct": round(100 * (new / old - 1), 2),
                        "vs_short_pct": round(100 * (new / short - 1), 2),
                    }
                )
    save("trials.csv", trials)
    save("summary.csv", summary)


if __name__ == "__main__":
    main()
