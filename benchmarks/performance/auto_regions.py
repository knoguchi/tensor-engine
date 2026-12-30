"""Check automatic discovery and prepared execution against saved #112."""
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from regions import extract, key, read

history = Path(__file__).resolve().parent / "history"


def samples(folder, name="regions"):
    grouped = defaultdict(list)
    for r in read(folder, name):
        if r["policy"] == "1":
            grouped[key(r)].append(r)
    traces = {key(r): r for r in read(folder, "kernels") if r["policy"] == "1"}
    assert grouped.keys() == traces.keys() and len(grouped) == 50
    for case, group in grouped.items():
        assert sorted(int(t["trial"]) for t in group) == list(range(1, 22))
        assert all(math.isfinite(float(t["max_error"])) for t in group)
        peak, = {int(t["peak_bytes"]) for t in group}
        plan, = {(r["left"], r["right"]) for r in group}
        ns = median(int(t["elapsed_ns"]) for t in group)
        assert ns > 0
        yield case, (ns, peak, plan, traces[case], group)


def report(folder):
    baseline = dict(samples(history / "regions"))
    runs = [dict(samples(folder, "regions"+i)) for i in ("", "2", "3")]
    assert all(baseline.keys() == run.keys() for run in runs)
    print("| Graph | K×N / M | Rows | Discover / prepare µs | Median µs | Saved | Launches | H2D / D2H bytes | Peak bytes |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for kind in ("fork", "join", "all"):
        changes, setup, peaks = [], [], []
        launches = upload = download = 0
        for case, (old, peak, plan, trace, _) in baseline.items():
            graph, k, n, m, rows, _ = case
            if kind not in (graph, "all"):
                continue
            observations = []
            for run in runs:
                elapsed, high, choices, events, group = run[case]
                assert (peak, plan, trace) == (high, choices, events), case
                discover, = {int(t["discovery_ns"]) for t in group}
                prepare, = {int(t["prepare_ns"]) for t in group}
                assert discover > 0 and prepare > 0
                observations.append((elapsed, discover, prepare))
            ns, discover, prepare = map(median, zip(*observations))
            setup.append((discover, prepare))
            count = len(trace["kernels"].split())
            launches += count
            upload += int(trace["h2d"])
            download += int(trace["d2h"])
            peaks.append(peak)
            changes.append(1 - ns/old)
            if kind != "all":
                print(f"| {graph} | {k}×{n} / {m} | {rows} | {discover/1000:.3f} / {prepare/1000:.3f} "
                      f"| {old/1000:.3f} / {ns/1000:.3f} | {changes[-1]:.2%} | {count} "
                      f"| {trace['h2d']} / {trace['d2h']} | {peak} |")
        print(kind, "faster", sum(x > 0 for x in changes), "median", median(changes),
              "worst", min(changes), "best", max(changes), "setup ns", list(map(median, zip(*setup))),
              "launches", launches, "H2D", upload, "D2H", download, "peak", max(peaks), file=sys.stderr)


if __name__ == "__main__":
    directory = history / "auto-regions"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        extract(directory)
    report(directory)
