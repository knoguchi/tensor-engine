"""Replay automatic K schedule timing and overlap versus both stored baselines."""
import sys
from pathlib import Path
from statistics import median

from k_pipeline import HISTORY, MIB, overlap, samples, trace


def report(folder, size, trials):
    baseline = HISTORY / "k-panel-pipeline"
    csv = size + ".csv"
    sync = samples(HISTORY / "stream-weights" / csv, 1, trials)
    pipe = samples(baseline / csv, 2, trials)
    auto = samples(folder / csv, None, trials)
    assert list(sync) == list(pipe) == list(auto)
    assert len(auto) == (6 if size == "small" else 2)
    traces = [trace(baseline, size + "-" + mode) for mode in ("sync", "async")]
    traces.append(trace(folder, size + "-auto"))
    for key in auto:
        m, k, n, budget = key
        choices = {r["mode"] for r in auto[key].values()}
        assert choices in ({1}, {2})
        mode = "sync" if choices == {1} else "async"
        times, peaks, rates = [], [], []
        for runs, events, path in zip((sync, pipe, auto), traces, ("sync", "async", mode)):
            rows = runs[key]
            times.append(median(row["ns"] for i, row in rows.items() if i or trials == 2) / 1e6)
            peaks.append(max(r["peak"] for r in rows.values()) / MIB)
            rates.append(overlap(events, m, k, n, path))
        assert rates[0] == (0, 0)
        assert peaks[2] == peaks[0 if mode == "sync" else 1]
        delta = [100 * (times[2] / ref - 1) for ref in times[:2]]
        print(f"| {m} × {k} × {n} | {budget//MIB} | {mode} | "
              f"{times[0]:.3f} / {times[1]:.3f} / {times[2]:.3f} | "
              f"{delta[0]:+.2f}% / {delta[1]:+.2f}% | "
              f"{4*(m+n)*k/MIB:.3f} / {4*m*n/MIB:.3f} | "
              f"{peaks[0]:.3f} / {peaks[1]:.3f} / {peaks[2]:.3f} | "
              f"{rates[1][0]:.2f}% / {rates[2][0]:.2f}% | "
              f"{rates[1][1]:.2f}% / {rates[2][1]:.2f}% |")
    assert all(next(t, None) is None for t in traces)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HISTORY / "k-panel-cost"
    print("| M × K × N | Budget | Auto | Time ms | vs #141 / #142 | H2D / D2H | Peak | W overlap | Kernel overlap |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    report(root, "small", 7)
    report(root, "large", 2)
