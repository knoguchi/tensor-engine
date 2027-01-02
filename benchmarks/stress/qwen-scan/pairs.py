"""Check alternating runs and compute within-round changes."""

import argparse
import csv
import re
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--extended", action="store_true")
parser.add_argument("logs", type=Path, nargs="?")
args = parser.parse_args()
runs = 41 if args.extended else 6
file = root / ("extended.csv" if args.extended else "pairs.csv")
if args.logs:
    with file.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["prompt", "round", "revision", "run", "prefill_ns", "decode_ns", "ids"]
        )
        for p in sorted(args.logs.glob("*.out")):
            rows = re.findall(r"^(\d+) (\d+)$", p.read_text(), re.MULTILINE)
            if (
                len(rows) != runs * 17
                or "P-core CPU 8" not in p.with_suffix(".err").read_text()
            ):
                raise ValueError(p)
            for i in range(runs):
                data = rows[17 * i : 17 * i + 17]
                w.writerow(
                    [
                        *p.stem.split("-"),
                        i,
                        data[0][0],
                        sum(int(x) for x, _ in data[1:]),
                        " ".join(t for _, t in data),
                    ]
                )
with file.open() as f:
    samples = list(csv.DictReader(f))
with (root.parent / "qwen-grouped/wide.csv").open() as f:
    expected = {
        s["prompt"]: s["ids"] for s in csv.DictReader(f) if s["mode"] == "bfptx"
    }
if any(s["ids"] != expected[s["prompt"]] for s in samples):
    raise ValueError("prediction mismatch")
for n in ["32", "128"]:
    for field, count in [("prefill_ns", int(n)), ("decode_ns", 16)]:
        rates = []
        for v in ["270", "271"]:
            times = []
            for i in range(10):
                rows = [
                    s
                    for s in samples
                    if (s["prompt"], s["revision"], s["round"]) == (n, v, str(i))
                ]
                if sorted(int(r["run"]) for r in rows) != list(range(runs)):
                    raise ValueError((n, v, i))
                times.append(median(int(s[field]) for s in rows if s["run"] != "0"))
            rates.append(times)
        changes = [x / y for x, y in zip(*rates, strict=True)]
        print(
            n,
            field,
            *[round(count * 1e9 / median(series), 1) for series in rates],
            round((median(changes) - 1) * 100, 2),
            sum(x > 1 for x in changes),
        )
