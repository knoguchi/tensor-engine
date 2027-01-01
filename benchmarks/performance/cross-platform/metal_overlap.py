"""Intersect Metal GPU command windows and shared-buffer copy times."""

import csv
import gzip
import sys
from pathlib import Path


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        assert 0 < a <= b
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def intersection(copies, commands):
    i = total = 0
    for a, b in union(copies):
        while i < len(commands) and commands[i][1] <= a:
            i += 1
        j = i
        while j < len(commands) and commands[j][0] < b:
            lo, hi = commands[j]
            total += min(b, hi) - max(a, lo)
            j += 1
    return total


def measure(path, wind):
    events = []
    if path.exists():
        lines = path.read_text().splitlines()
    else:
        with gzip.open(str(path) + ".gz", "rt") as data:
            lines = data.readlines()
    for line in lines:
        if line.startswith("interval,"):
            _, kind, a, b, n = line.split(",")
            events.append((kind, int(a), int(b), int(n)))
    if not wind and sum(k == "down" for k, *_ in events) != 1328:
        raise ValueError("expected one weather trajectory with 1,328 field reads")
    if wind:
        # Remove the entire warm-up, including shared inputs.
        assert sum(k == "down" for k, *_ in events) == 352
        start = [
            i for i, (k, _, _, n) in enumerate(events) if k == "up" and n == 884736
        ]
        assert len(start) == 12
        events = events[start[2] :]
    commands = union((a, b) for k, a, b, _ in events if k == "gpu")
    assert commands
    for direction in ("up", "down", "both"):
        copies = [
            (a, b)
            for k, a, b, _ in events
            if k in ("up", "down") and direction in (k, "both")
        ]
        volume = sum(
            n
            for k, _, _, n in events
            if k in ("up", "down") and direction in (k, "both")
        )
        duration = sum(b - a for a, b in union(copies))
        overlap = intersection(copies, commands)
        yield direction, volume, duration, overlap, f"{100 * overlap / duration:.3f}"


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "revision",
            "case",
            "runs",
            "direction",
            "bytes",
            "copy_ns",
            "overlap_ns",
            "overlap_pct",
        ]
    )
    for rev in sys.argv[2:]:
        for case in ("wind", "weather"):
            for row in measure(
                Path(sys.argv[1]) / f"{case}{rev}.trace", case == "wind"
            ):
                w.writerow([rev, case, 10 if case == "wind" else 1, *row])
