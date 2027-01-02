"""Create a measured cost table and summarize isolated verification runs."""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

from summary import read, summarize

root = Path(sys.argv[2])


def trace(folder):
    return [
        tuple(map(int, line.split(",")))
        for line in (folder / "locks.strategies").read_text().splitlines()
    ]


if sys.argv[1] == "profile":
    print(Path(sys.argv[3]).read_text().rstrip())
    for case in ("tight", "expression", "replay"):
        for mode in sorted((root / case).glob("*")):
            folder = mode / "c"
            metadata, key = (folder / "locks.keys").read_text().splitlines()[-1].split(" | ", 1)
            rows = trace(folder)
            # A forced request may still be ineligible for a CUDA graph.
            if mode.name.endswith(",replay") and not any(row[5] for row in rows):
                continue
            warm = sorted(
                wait + held for _, wait, held in read(folder / "requests/2/locks.csv")
            )
            # Two callers each submit three requests before warm measurements.
            cold = [
                wait + held for _, wait, held in
                (tuple(map(int, line.split(","))) for line in
                 (folder / "locks.csv").read_text().splitlines()[:6])
            ]
            steady = int(median(warm))
            setup = max(0, max(cold) - steady)
            peak = max(r[0] for r in rows)
            p95 = warm[(len(warm) * 95 + 99) // 100 - 1]
            print(f"plan {metadata} {mode.name} {steady} {p95} {setup} {peak} | {key}")
else:
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow([
        "case", "mode", "path", "clients", "calls", "qps", "mean_ms", "p95_ms",
        "upload_bytes", "download_bytes", "peak_vram_mib", "working_peak_bytes",
        "fused_steps", "tiled_steps", "streamed_steps", "captures", "replays",
        "dominant_partition_fusion_replay",
    ])
    for case in ("dense", "tight", "expression", "replay"):
        for mode in sorted((root / case).glob("*")):
            for path in ("c", "ch"):
                folder = mode / path
                if not folder.exists():
                    continue
                records = trace(folder)
                offset = 0
                for trial in sorted((folder / "requests").iterdir()):
                    clients = int(trial.name)
                    timing = summarize(trial, clients, 1024)
                    uploads = read(trial / "placement.csv")
                    start = offset + 3 * clients
                    offset = start + timing[0]
                    traces = records[start:offset]
                    assert len(traces) == timing[0]
                    columns = list(zip(*traces))
                    selected, _ = Counter(t[6:] for t in traces).most_common(1)[0]
                    out.writerow([
                        case, mode.name, path, clients, timing[0],
                        *[round(timing[i], 6) for i in (1, 2, 4)],
                        int(mean(x[2] for x in uploads)), int(mean(x[3] for x in uploads)),
                        timing[12], max(columns[0]),
                        *[round(mean(c), 6) for c in columns[1:4]],
                        sum(columns[4]), sum(columns[5]),
                        "/".join(map(str, selected)),
                    ])
