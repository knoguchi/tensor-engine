"""Compare six CUDA modes against archived Wide predictions and durations."""

import argparse
import csv
import re
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
base = root.parent / "qwen-sums"
parser = argparse.ArgumentParser()
parser.add_argument("--scan", action="store_true")
parser.add_argument("logs", type=Path, nargs="?")
args = parser.parse_args()
if args.scan:
    base, root = root, root.parent / "qwen-scan"
modes = ("fp", "fpgraph", "bf", "bfgraph", "bfptx", "bfptxgraph")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, fields, rows):
    with (root / name).open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(fields.split())
        out.writerows(rows)


def extract(logs):
    for p in sorted(logs.glob("*-*-*.out")):
        prompt, rep, mode = p.stem.split("-")
        stderr = p.with_suffix(".err").read_text()
        if "P-core CPU 8" not in stderr or "grouped_dispatches: 12," not in stderr:
            raise ValueError(p)
        if args.scan and "scan_dispatches: 102," not in stderr:
            raise ValueError(f"Unexpected rank-one scan count in {p}")
        predictions = re.findall(r"^(\d+) (\d+)$", p.read_text(), re.MULTILINE)
        if len(predictions) != 102:
            raise ValueError(p)
        for i in range(6):
            seq = predictions[17 * i : 17 * (i + 1)]
            yield (
                prompt,
                rep,
                mode,
                i,
                seq[0][0],
                sum(int(t) for t, _ in seq[1:]),
                " ".join(idx for _, idx in seq),
            )


if args.logs:
    write(
        "wide.csv",
        "prompt round mode run prefill_ns decode16_ns ids",
        extract(args.logs),
    )
data = read(root / "wide.csv")
previous = read(base / "wide.csv")
if args.scan:
    controls = [
        dict(
            r,
            field="prefill_ns" if r["phase"] == "prefill" else "decode16_ns",
            current_tok_s=r["current_session_median"],
        )
        for r in read(base / "summary.csv")
    ]
else:
    controls = read(base / "paired.csv")
llama = read(root.parent / "qwen-replay" / "rates.csv")
summary = []
for prompt in ("32", "128"):
    ref = next(r for r in llama if r["prompt"] == prompt and r["mode"] == "llama")
    for mode in modes:

        def select(rows, prompt=prompt, mode=mode):
            return [r for r in rows if r["prompt"] == prompt and r["mode"] == mode]

        old = select(previous)
        new = select(data)
        expected = {r["ids"] for r in old}
        if len(expected) != 1 or {r["ids"] for r in new} != expected:
            raise ValueError((prompt, mode, "prediction mismatch"))
        if len(new) != 48 or {(int(r["round"]), int(r["run"])) for r in new} != {
            (i, j) for i in range(8) for j in range(6)
        }:
            raise ValueError((prompt, mode, "incomplete"))
        for phase, field, num in [
            ("prefill", "prefill_ns", int(prompt)),
            ("decode", "decode16_ns", 16),
        ]:

            def rate(rows, num=num, field=field):
                return (
                    num * 1e9 / median(int(r[field]) for r in rows if r["run"] != "0")
                )

            before = rate(old)
            current = rate(new)
            control = next(
                (
                    float(r["current_tok_s"])
                    for r in select(controls)
                    if r["field"] == field
                ),
                None,
            )
            med = (
                num
                * 1e9
                / median(
                    median(
                        int(r[field])
                        for r in new
                        if int(r["round"]) == i and r["run"] != "0"
                    )
                    for i in range(8)
                )
            )
            summary.append(
                [
                    prompt,
                    mode,
                    phase,
                    round(before, 2),
                    round(current, 2),
                    round(100 * (current / before - 1), 2),
                    ref[phase],
                    round(float(ref[phase]) / current, 3),
                    control,
                    round(med, 2),
                    round(100 * (med / control - 1), 2) if control else "",
                ]
            )
write(
    "summary.csv",
    "prompt mode phase saved current change_pct llama llama_over_current saved_control current_session_median change_vs_control_pct",
    summary,
)

kernel = "rank_one_scan_f32" if args.scan else "grouped_rows_f32"
label = "scan" if args.scan else "grouped"
kernels = []
for folder in (base, root):
    detail = read(folder / "detail.csv")
    for mode in ("fp", "bf", "bfptx", "bfptxgraph"):
        for phase, count in [("prefill", 2), ("decode", 32)]:
            all_rows = [
                r
                for r in detail
                if r["tag"] == mode and r["phase"] == phase and r["kind"] == "kernel"
            ]
            group = [r for r in all_rows if r["name"] == kernel]
            calls = sum(int(r["calls"]) for r in group)
            if not all_rows or calls != (
                count if args.scan else (4 if phase == "prefill" else 0)
            ):
                raise ValueError((folder, mode, phase))
            kernels.append(
                [
                    folder.name,
                    mode,
                    phase,
                    calls / count,
                    round(sum(int(r["ns"]) for r in group) / count / 1000, 3),
                    round(sum(int(r["ns"]) for r in all_rows) / count / 1000, 3),
                ]
            )
write(
    "kernels.csv",
    f"source mode phase {label}_calls {label}_us total_kernel_us",
    kernels,
)
