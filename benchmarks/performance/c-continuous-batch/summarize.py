"""Compare the C binding with independent and packed Rust execution."""

import csv
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median
import sys


def read(path):
    rounds, requests, controls = {}, {}, {}
    with path.open() as stream:
        for kind, slots, trial, *fields in csv.reader(stream):
            key = (int(slots), int(trial))
            values = tuple(map(int, fields))
            if kind == "round":
                rounds[key] = values
            elif kind == "request":
                requests[(*key, values[0])] = values[1:]
            elif kind == "control":
                controls[(key[0], values[0])] = values[2:]
            else:
                raise ValueError(f"unknown row {kind}")
    return rounds, requests, controls


out = Path(sys.argv[1])
rust_rounds, rust_requests, controls = read(out / "rust.csv")
c_rounds, c_requests, _ = read(out / "c.csv")
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(("slots", "trials", "requests_per_trial", "tokens_per_trial",
                 "median_ms", "tokens_per_s", "p95_request_ms", "peak_active_pages",
                 "reused_pages", "independent_matches", "packed_matches"))

for slots in (0, 1, 2, 4, 8):
    rounds, requests = (c_rounds, c_requests) if slots else (rust_rounds, rust_requests)
    times = [data for (s, _), data in rounds.items() if s == slots]
    rows = [(trial, id, latency, tokens)
            for (s, trial, id), (latency, *tokens) in requests.items() if s == slots]
    latencies = sorted(row[2] for row in rows)
    assert len(times) == 5 and len(rows) == 16 * len(times)
    total = 0
    independent = 0
    packed = 0
    for trial, id, _, tokens in rows:
        _, *baseline = rust_requests[0, trial, id]
        total += len(tokens)
        independent += sum(a == b for a, b in zip(tokens, baseline, strict=True))
        if slots:
            reference = tuple(tokens) == controls[slots, id]
            if not reference:
                raise ValueError(f"packed parity failed for slots={slots}, round={trial}, request={id}")
            packed += len(tokens)
    count = total // len(times)
    duration = median(row[0] for row in times) / 1e9
    _, _, peak, reused = map(max, zip(*times))
    writer.writerow((slots, len(times), 16, count, f"{duration * 1000:.3f}",
                     f"{count / duration:.3f}", f"{latencies[ceil(0.95 * len(rows)) - 1] / 1e6:.3f}",
                     peak, reused, f"{independent}/{total}", f"{packed}/{total}" if slots else ""))
