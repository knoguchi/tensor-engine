"""Verify all predictions and compare warm runs and NVTX kernel totals."""

import csv
import re
import sys
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
before = here.parent / "qwen-replay"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, header, rows):
    with (here / name).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def extract(root):
    for path in sorted(root.glob("*-*-*.out")):
        n, r, mode, *version = path.stem.split("-")
        if "P-core CPU 8" not in path.with_suffix(".err").read_text():
            raise ValueError(path)
        data = re.findall(r"^(\d+) (\d+)$", path.read_text(), re.MULTILINE)
        if len(data) != 102:
            raise ValueError(path)
        for i in range(0, 102, 17):
            part = data[i : i + 17]
            yield (
                n,
                r,
                mode,
                *version,
                i // 17,
                part[0][0],
                sum(int(t) for t, _ in part[1:]),
                " ".join(k for _, k in part),
            )


if len(sys.argv) > 1:
    write(
        "wide.csv",
        "prompt round mode run prefill_ns decode16_ns ids",
        extract(Path(sys.argv[1])),
    )
old = read(before / "wide.csv")
new = read(here / "wide.csv")
rates = read(before / "rates.csv")
details = [read(d / "detail.csv") for d in [before, here]]
summary = []
kernels = []
for n in ["32", "128"]:
    saved = {row["mode"]: row for row in rates if row["prompt"] == n}
    for mode, base in saved.items():
        if mode == "llama":
            continue
        samples = [row for row in new if row["prompt"] == n and row["mode"] == mode]
        expected = {r["ids"] for r in old if r["mode"] == mode and r["prompt"] == n}
        if len(expected) != 1 or any(r["ids"] not in expected for r in samples):
            raise ValueError((n, mode, "predictions"))
        runs = {(int(r["round"]), int(r["run"])) for r in samples}
        if len(samples) != len(runs) or runs != {
            (i, j) for i in range(int(n) // 16) for j in range(6)
        }:
            raise ValueError((n, mode, "runs"))
        for phase, field, tokens in [
            ("prefill", "prefill_ns", int(n)),
            ("decode", "decode16_ns", 16),
        ]:
            speed = (
                tokens * 1e9 / median(int(r[field]) for r in samples if r["run"] != "0")
            )
            prev = float(base[phase])
            llama = float(saved["llama"][phase])
            summary.append(
                [
                    n,
                    mode,
                    phase,
                    prev,
                    round(speed, 2),
                    round(100 * (speed / prev - 1), 2),
                    llama,
                    round(llama / speed, 3),
                ]
            )
            if n == "128" and mode in ("fp", "bf", "bfptx", "bfptxgraph"):
                for key in [
                    "expression_post_sum",
                    "expression_register_sum",
                    "short_sums",
                    "all",
                ]:
                    values = []
                    for detail in details:
                        rows = [
                            r
                            for r in detail
                            if r["tag"] == mode
                            and r["phase"] == phase
                            and r["kind"] == "kernel"
                            and (
                                key == "all"
                                or key == r["name"]
                                or (
                                    key == "short_sums"
                                    and r["name"]
                                    in (
                                        "expression_post_sum",
                                        "expression_register_sum",
                                    )
                                )
                            )
                        ]
                        divisor = 2 if phase == "prefill" else 32
                        values.extend(
                            [
                                sum(int(r["calls"]) for r in rows) / divisor,
                                round(
                                    sum(int(r["ns"]) for r in rows) / divisor / 1000, 3
                                ),
                            ]
                        )
                    kernels.append([mode, phase, key, *values])
write(
    "summary.csv",
    "prompt mode phase saved current change_pct llama llama_over_current",
    summary,
)
write(
    "kernels.csv",
    "mode phase kernel saved_calls saved_us current_calls current_us",
    kernels,
)

if len(sys.argv) > 2:
    write(
        "control.csv",
        "prompt round mode version run prefill_ns decode16_ns ids",
        extract(Path(sys.argv[2])),
    )
control = read(here / "control.csv")
paired = []
for n, m in sorted({(r["prompt"], r["mode"]) for r in control}):
    rows = [r for r in control if r["prompt"] == n and r["mode"] == m]
    expected = {r["ids"] for r in old if r["mode"] == m and r["prompt"] == n}
    if len(rows) != 96 or {r["ids"] for r in rows} != expected:
        raise ValueError((n, m))
    for field, unit in [("prefill_ns", int(n)), ("decode16_ns", 16)]:
        times = []
        for v in ("268", "269"):
            groups = []
            for i in range(8):
                calls = [r for r in rows if r["version"] == v and int(r["round"]) == i]
                if sorted(r["run"] for r in calls) != list("012345"):
                    raise ValueError((n, m, v, i))
                groups.append(median(int(r[field]) for r in calls if r["run"] != "0"))
            times.append(groups)
        ratios = [x / y for x, y in zip(*times, strict=True)]
        paired.append(
            [
                n,
                m,
                field,
                *[round(unit * 1e9 / median(g), 2) for g in times],
                round(100 * (median(ratios) - 1), 2),
                sum(x > 1 for x in ratios),
            ]
        )
write(
    "paired.csv",
    "prompt mode field control_tok_s current_tok_s paired_change_pct wins",
    paired,
)
