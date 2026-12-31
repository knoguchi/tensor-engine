"""Replay #141 timings and CUDA traces for K panel double buffering."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from tile_pipeline import intervals, trace

HISTORY = Path(__file__).resolve().parent / "history"
MIB = 1 << 20


def samples(path, mode, trials):
    groups = defaultdict(dict)
    with path.open() as data:
        for raw in csv.DictReader(data):
            row = {key: int(value) for key, value in raw.items()}
            if mode is not None and row["mode"] != mode:
                continue
            key = tuple(row[name] for name in ("m", "k", "n", "budget"))
            m, k, n, budget = key
            assert row["error"] == 0 and 0 < row["peak"] <= budget
            assert row["h2d"] == 4 * (m+n)*k and row["d2h"] == 4*m*n
            assert row["trial"] not in groups[key]
            groups[key][row["trial"]] = row
    for runs in groups.values():
        assert set(runs) == set(range(trials))
    return groups


def overlap(events, m, k, n, mode):
    # Pageable sync downloads can appear as several CUPTI records.
    sent = received = 0
    uploads, kernels = [], []
    while received < 4*m*n:
        e = next(events)
        if e[2] == 1:
            sent += e[3]
            uploads.append(e)
        elif e[2] == 2:
            received += e[3]
        else:
            assert e[2] == 0
            kernels.append(e)
    assert (sent, received) == (4*(m+n)*k, 4*m*n)
    # These shapes have one output tile. The K pipeline submits W then
    # X on the same stream. Synchronous K tiling sends X first.
    weights = uploads[0 if mode == "async" else 1::2]
    assert sum(e[3] for e in weights) == 4*k*n
    pct, _, hidden, _ = intervals(weights + kernels)
    return pct, hidden


def report(folder, size, trials):
    old = samples(HISTORY / "stream-weights" / (size+".csv"), 1, trials)
    new = samples(folder / (size+".csv"), 2, trials)
    assert old.keys() == new.keys() and len(new) == (6 if size == "small" else 2)
    traces = {mode: trace(folder, size+"-"+mode) for mode in ("sync", "async")}
    for key in new:
        m, k, n, budget = key
        times, peaks = [], []
        for run in (old[key], new[key]):
            times.append(median(r["ns"] for i, r in run.items() if i or trials == 2)/1e6)
            peaks.append(max(r["peak"] for r in run.values())/MIB)
        sync, pipe = [overlap(events, m, k, n, mode) for mode, events in traces.items()]
        assert sync == (0, 0)
        print(f"| {m} × {k} × {n} | {budget//MIB} | {times[0]:.3f} | {times[1]:.3f} | "
              f"{100*(times[1]/times[0]-1):+.2f}% | {4*(m+n)*k/MIB:.3f} / {4*m*n/MIB:.3f} | "
              f"{peaks[0]:.3f} / {peaks[1]:.3f} | {pipe[0]:.2f}% | {pipe[1]:.2f}% |")
    assert all(next(t, None) is None for t in traces.values())


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HISTORY / "k-panel-pipeline"
    print("| M × K × N | Budget | #141 ms | Pipeline ms | Change | H2D / D2H | Peak sync / pipe | W overlap | Kernel overlap |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    report(root, "small", 7)
    report(root, "large", 2)
