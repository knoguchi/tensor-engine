"""Verify branch readbacks and report paired CUDA timings."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from tile_pipeline import history, trace


def report(folder):
    times = defaultdict(list)
    peaks = defaultdict(set)
    for run in range(1, 4):
        with (folder / f"run{run}.csv").open() as f:
            for row in csv.DictReader(f):
                m, n, depth, mode, trial, ns, peak, copied = map(int, list(row.values())[:8])
                assert copied == mode * m * n * 4
                if trial >= 3:
                    times[m, n, depth, mode].append(ns / 1000)
                    peaks[m, n, depth].add(peak)
    assert len(peaks) == 9
    events = trace(folder, "dag")
    print("| Rows | Width | GPU products | Blocking µs | Early µs | Time Δ | GPU peak MiB | D2H KiB | Early copy overlap |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, peak in sorted(peaks.items()):
        m, n, depth = key
        size = 4*m*n
        overlaps = []
        for trial in range(3):
            for mode in (trial % 2, 1 - trial % 2):
                up = 2*size + (4*n*n if trial == mode == 0 else 0)
                down = 2*size
                kernels, reads = [], []
                while down > 0:
                    a, b, kind, length, stream = next(events)
                    if kind == 1:
                        up -= length
                    elif kind == 2:
                        down -= length
                        reads.append((a, b, stream, length))
                    else:
                        kernels.append((a, b, stream))
                assert up == down == 0 and len(kernels) >= depth + 2
                a, b, stream, length = reads[0]
                assert a >= kernels[0][1]
                if mode:
                    assert stream != kernels[0][2] and length == size
                    overlaps.append(sum(max(0, min(b, y)-max(a, x))
                                        for x, y, _ in kernels)/(b-a))
                else:
                    assert a >= kernels[-2][1]
        both = [times[m, n, depth, i] for i in (0, 1)]
        assert len(peak) == 1 and all(len(t) == 36 for t in both)
        a, b = map(median, both)
        print(f"| {m} | {n} | {depth} | {a:.1f} | {b:.1f} | {b/a-1:+.2%} | "
              f"{next(iter(peak))/2**20:.3f} | {2*size//1024} | {median(overlaps):.1%} |")
    assert next(events, None) is None


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else history / "branch-prefetch")
