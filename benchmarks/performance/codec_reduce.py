"""Validate and summarize the codec_reduce example's measurements."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import median

path = Path(__file__).parent / "history/codec-reduce/black.csv.gz"
samples = defaultdict(dict)
with gzip.open(path, "rt") as stream:
    for row in csv.DictReader(stream):
        key = row["device"], int(row["blocks"]), row["case"], row["mode"]
        trial = int(row["round"]), int(row["trial"])
        assert row["matched"] == "true" and trial not in samples[key], (key, trial)
        samples[key][trial] = row

assert len(samples) == 64
expected = {(r, t) for r in range(2) for t in range(1, 10)}
for device in ("cpu", "cuda"):
    for count in (1, 1024):
        cases = sorted({k[2] for k in samples if k[:2] == (device, count)})
        assert len(cases) == 8
        changes = []
        print(device, count, "blocks | explicit/direct us | H2D/D2H B | explicit/direct peak B | time change")
        for case in cases:
            times, peaks = [], []
            traffic = set()
            for mode in ("explicit", "direct"):
                data = samples[device, count, case, mode]
                assert data.keys() == expected
                times.append(median(int(r["ns"]) for r in data.values()) / 1000)
                peak, = {int(r["peak"]) for r in data.values()}
                peaks.append(peak)
                for r in data.values():
                    traffic.add(tuple(int(r[k]) for k in ("h2d", "d2h", "compressed", "decoded")))
            (up, down, compressed, decoded), = traffic
            if device == "cuda":
                assert up == (compressed + 7) // 8 * 8 + 48 * count and down == 36 * count
                assert peaks[0] - peaks[1] == decoded
            else:
                assert up == down == 0 and peaks[0] * count == decoded
            changes.append(100 * (times[1] / times[0] - 1))
            print(f"{case} | {times[0]:.2f}/{times[1]:.2f} | {up}/{down} | "
                  f"{peaks[0]}/{peaks[1]} | {changes[-1]:+.2f}%")
        print(f"Median {median(changes):+.2f}%, faster in {sum(v < 0 for v in changes)}/8")
