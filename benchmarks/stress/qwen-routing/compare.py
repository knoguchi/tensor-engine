"""Compare Qwen4 Wide with the five archived #265 sessions per case."""

import csv
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import qwen


def save(name, rows):
    with (HERE / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def speed(rows, field, units):
    medians = []
    for session in range(1, 6):
        warm = [
            int(r[field])
            for r in rows
            if int(r["session"]) == session and int(r["run"]) > 0
        ]
        if len(warm) != 5:
            raise ValueError("expected five warm runs")
        medians.append(median(warm))
    return units * 1e9 / median(medians)


def main():
    with (HERE.parent / "qwen-projections/trials.csv").open() as f:
        old = list(csv.DictReader(f))
    trials, summary, counters, cold = [], [], [], []
    for device in ["mac-metal", "black-cuda"]:
        for n in [32, 128]:
            base = [r for r in old if r["device"] == device and int(r["prompt"]) == n]
            current = []
            for session in range(1, 6):
                prefix = Path("target/stress") / f"r{session}" / f"{device}-qwen-{n}"
                log = prefix.with_suffix(".log").read_text()
                if (
                    device == "black-cuda"
                    and "Benchmark affinity: P-core CPU 8" not in log
                ):
                    raise ValueError("wrong affinity")
                runs = list(qwen(prefix.with_suffix(".out").read_text().splitlines()))
                stats = {
                    key: int(re.search(key + r": (?:Some\()?(\d+)", log)[1])
                    for key in (
                        "grouped_dispatches",
                        "device_graphs",
                        "plan_hits",
                        "downloaded_bytes",
                        "uploaded_bytes",
                        "peak_pool_bytes",
                    )
                }
                if (
                    len(runs) != 6
                    or stats["grouped_dispatches"] != 12
                    or stats["downloaded_bytes"] != 6 * 17 * 4
                ):
                    raise ValueError(
                        f"unexpected routing or incomplete session at {prefix}"
                    )
                counters.append(
                    {"device": device, "prompt": n, "session": session, **stats}
                )
                for run, pp, tg, ids in runs:
                    expected = next(
                        r
                        for r in base
                        if int(r["session"]) == session and int(r["run"]) == run
                    )
                    if ids != expected["ids"]:
                        raise ValueError(f"prediction mismatch at {prefix} run {run}")
                    current.append(
                        {
                            "device": device,
                            "prompt": n,
                            "session": session,
                            "run": run,
                            "prefill_ns": pp,
                            "decode16_ns": tg,
                            "ids": ids,
                        }
                    )
            trials.extend(current)
            cold.append(
                {
                    "device": device,
                    "prompt": n,
                    **{
                        key: round(
                            median(
                                int(r["prefill_ns"]) for r in data if int(r["run"]) == 0
                            )
                            / 1e6,
                            3,
                        )
                        for key, data in [("cold_265_ms", base), ("cold_ms", current)]
                    },
                }
            )
            for field, units in [("prefill_ns", n), ("decode16_ns", 16)]:
                before = speed(base, field, units)
                after = speed(current, field, units)
                summary.append(
                    {
                        "device": device,
                        "prompt": n,
                        "phase": field.split("_")[0],
                        "tok_s_265": round(before, 2),
                        "tok_s": round(after, 2),
                        "change_pct": round(100 * (after / before - 1), 2),
                    }
                )
    save("cold.csv", cold)
    save("summary.csv", summary)
    save("trials.csv", trials)
    save("counters.csv", counters)


if __name__ == "__main__":
    main()
