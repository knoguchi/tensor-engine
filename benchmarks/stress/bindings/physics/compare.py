"""Check the measured trajectories against the previous replay snapshots."""

import argparse
import csv
import sys
from pathlib import Path

replay = Path(__file__).resolve().parents[2] / "replay" / "physics"
sys.path.insert(0, str(replay))
import report


def bindings(suite):
    # Capture the complete model group before release invalidates its nodes.
    records = []
    for line in (report.base / "replay" / f"{suite}.trace").read_text().splitlines():
        if line.startswith("cuda_regions,"):
            fields = dict(part.split("=") for part in line.split(",")[1:])
            records.append((int(fields["reused"]), int(fields["updated"])))
    if len(records) != 13 or len(set(records[1::4])) != 1:
        raise ValueError(f"{suite} inconsistent binding counters")
    if any(not (0 <= updated <= reused and reused > 0) for reused, updated in records):
        raise ValueError(f"{suite} invalid binding counters")
    return {"wind": records[0], "weather": records[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory of #230 replay snapshots")
    args = parser.parse_args()
    # Absolute path selects archived snapshots while the second entry uses
    # the new files in target/physics-replay/replay.
    report.modes = (args.archive.resolve(strict=True), "replay")
    with (replay / "results.csv").open() as f:
        reader = csv.reader(f)
        header = next(reader)
        saved = {(r[0], r[1]): r for r in reader if r[2] == "replay"}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(header + ["change_pct", "reused", "updated"])
    for suite, steps, weather in [("simulations", 256, 1200), ("long", 4096, 2400)]:
        counts = bindings(suite)
        for row in report.results(suite, steps, weather):
            key = row[0], str(row[1])
            previous = saved[key]
            if row[2] != "replay":
                if list(map(str, row[3:])) != previous[3:]:
                    raise ValueError(f"archived baseline mismatch for {key}")
                continue
            row[2] = "persistent"
            change = 100 * (row[4] / float(previous[4]) - 1)
            writer.writerow(row + [f"{change:.2f}", *counts[row[0]]])


if __name__ == "__main__":
    main()
