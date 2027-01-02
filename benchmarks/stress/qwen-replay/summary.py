"""Rebuild aggregate rates and verify each session against #267."""

import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


old = [r for r in read("../qwen-plans/trials.csv") if r["device"] == "black-cuda"]
current = read("trials.csv")
results = []
for prompt in ("32", "128"):
    base = [r for r in old if r["prompt"] == prompt]
    expected = {r["ids"] for r in base}
    if len(expected) != 1 or len(base) != 30:
        raise ValueError("inconsistent #267 control")
    rates = {}
    for mode in ("267-direct", "267-replay", "268-replay", "268-direct"):
        saved = mode == "267-direct"
        rows = (
            base
            if saved
            else [r for r in current if r["mode"] == mode and r["prompt"] == prompt]
        )
        groups = []
        for i in range(1, 6 if saved else 7):
            session = [r for r in rows if int(r["session" if saved else "round"]) == i]
            if sorted(int(r["run"]) for r in session) != list(range(6)) or any(
                r["ids"] not in expected for r in session
            ):
                raise ValueError(f"invalid session {prompt} {mode} {i}")
            groups.append([r for r in session if int(r["run"])])
        output = {"prompt": prompt, "mode": mode}
        for field, unit in (("prefill_ns", int(prompt)), ("decode16_ns", 16)):
            samples = [median(int(r[field]) for r in group) for group in groups]
            rates[mode, field] = samples
            phase = field.split("_")[0]
            output[phase + "_tok_s"] = round(unit * 1e9 / median(samples), 2)
            output[phase + "_vs_saved_pct"] = round(
                100 * (median(rates["267-direct", field]) / median(samples) - 1), 2
            )
            if mode == "268-replay":
                output[phase + "_paired_pct"] = round(
                    100
                    * (
                        median(
                            x / y
                            for x, y in zip(
                                rates["267-replay", field], samples, strict=True
                            )
                        )
                        - 1
                    ),
                    2,
                )
            else:
                output[phase + "_paired_pct"] = ""
        for field in ("captures", "replays", "invalidations", "reused", "updated"):
            values = {int(r.get(field, 0)) for r in rows}
            if len(values) != 1:
                raise ValueError(f"varying counters for {mode} {field}")
            output[field] = values.pop()
        results.append(output)
with (ROOT / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
