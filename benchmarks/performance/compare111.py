"""Compare #119 with #111 on both historical placement and later branch fixtures."""
from statistics import median
import sys
from pathlib import Path

import fusion
from collections import defaultdict
from fusion_cost import read, times
from regions import key
from placement_variance import launches, sweep
from short_graph import history, samples, extract, comparison


def branches(folder):
    runs = [dict(samples(folder, "regions"+i)) for i in ("", "2", "3")]
    result = {}
    for key, (_, peak, plan, trace, _) in runs[0].items():
        assert all(r[key][1:4] == (peak, plan, trace) for r in runs)
        result[key] = (median(r[key][0] for r in runs), peak, len(trace["kernels"].split()),
                       int(trace["h2d"]), int(trace["d2h"]))
    return result


def placement(folder):
    counts = launches(folder)
    return {key: (ns, peak, counts.get((*key, 1), 0), plan)
            for key, (ns, peak, plan) in sweep(folder)}


def report(old, new, branch):
    assert old.keys() == new.keys()
    changes = {}
    print("| Graph | Shape | Rows | µs #111 / #119 | Saved | Launches | Peak bytes |",
          "H2D / D2H bytes |" if branch else "Plan |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for key, (a, peak, count, *details) in old.items():
        b, high, launches_now, *current = new[key]
        assert details == current
        changes[key] = 1-b/a
        graph, shape, rows = ((key[0], f"{key[1]}×{key[2]} / {key[3]}", key[4])
                              if branch else key)
        print(f"| {graph} | {shape} | {rows} | {a/1000:.3f} / {b/1000:.3f} | "
              f"{changes[key]:.2%} | {count} / {launches_now} | {peak} / {high} | "
              f"{' / '.join(map(str, details))} |")
    for kind in ["all"] + (["fork", "join"] if branch else ["Cpu", "GPU"]):
        vals = {k: v for k, v in changes.items() if kind == "all" or
                kind == (k[0] if branch else ("Cpu" if old[k][3] == "Cpu" else "GPU"))}
        print(kind, len(vals), sum(x > 0 for x in vals.values()), median(vals.values()),
              min(vals, key=vals.get), min(vals.values()),
              [(sum(data[k][2] for k in vals), max(data[k][1] for k in vals))
               for data in (old, new)], file=sys.stderr)
    print()


def interleaved(folder, versions, branch):
    def run(path):
        if not branch:
            return {k: t[0] for k, t in times(path).items()}
        values = defaultdict(list)
        for r in read(path):
            values[key(r)].append(int(r["elapsed_ns"]))
        assert len(values) == 50 and all(len(v) == 21 for v in values.values())
        return {k: median(v) for k, v in values.items()}

    tables = []
    for name in versions:
        rounds = [run(folder / f"{name}{i}.csv") for i in range(1, 5)]
        tables.append({k: median(r[k] for r in rounds) for k in rounds[0]})
    targets = (("join", 127, 255, 255, 64, 1), ("join", 128, 512, 512, 512, 1)) if branch else (
        ("silu", "512x128", 1), ("sum", "8x128", 8), ("sigmoid", "512x512", 1))
    for k in targets:
        print(k, [t[k] for t in tables], file=sys.stderr)
    for name, table in zip(versions, tables[:-1]):
        values = {k: 1-tables[-1][k]/t for k, t in table.items()}
        print("paired", name, sum(x > 0 for x in values.values()), median(values.values()),
              min(values, key=values.get), min(values.values()), file=sys.stderr)


def alignment(folder):
    for name in ("old", "new"):
        samples = defaultdict(list)
        for i in (1, 2):
            for row in read(folder / f"align{name}{i}.csv"):
                if row["method"] == "1":
                    samples[int(row["offset_bytes"])].append(int(row["elapsed_ns"]))
        assert len(samples) == 4 and all(len(v) == 744 for v in samples.values())
        print(name, {k: median(v) for k, v in sorted(samples.items())}, file=sys.stderr)


if __name__ == "__main__":
    root = history / "review119"
    if len(sys.argv) > 1:
        root = Path(sys.argv[1]).resolve()
        for name in ("legacy", "revised"):
            extract(root / name)
        fusion.extract(root / "cost119")
    report(branches(root / "legacy"), branches(root / "revised"), True)
    report(placement(history / "placement-variance"), placement(root / "cost119"), False)
    alignment(root / "paircost")
    interleaved(root / "balanced", ("prior", "before", "after", "new"), True)
    interleaved(root / "paircost", ("old", "new"), False)
    comparison(root / "revised", "wide-join", 119, "fork-graph", 117)
