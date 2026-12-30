"""Alternate isolated servers, reversing order each round. Keep individual trials."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--select", type=int, nargs=3, help="assemble three completed rounds")
args = parser.parse_args()
if not args.select:
    for i in range(args.start, args.start + args.rounds):
        for variant in (("before", "after") if i % 2 == 0 else ("after", "before")):
            print(variant, i, flush=True)
            v = Path(variant)
            if (v / f"round-{i}-samples.csv").exists():
                raise SystemExit("round already exists")
            subprocess.run([sys.executable, "server.py", variant, "--single"], check=True)
            for filename in ("sql.csv", "samples.csv"):
                (v / filename).rename(v / f"round-{i}-{filename}")
else:
    if len(set(args.select)) != 3:
        raise ValueError("three distinct rounds required")
    for v in (Path("before"), Path("after")):
        for filename in ("sql.csv", "samples.csv"):
            with (v / filename).open("w") as dst:
                out = csv.writer(dst, lineterminator="\n")
                for trial, i in enumerate(args.select):
                    with (v / f"round-{i}-{filename}").open() as src:
                        header, *data = csv.reader(src)
                    if not trial:
                        out.writerow(header)
                    for row in data:
                        if row[1] == "-1":
                            continue
                        row[1] = trial
                        out.writerow(row)
