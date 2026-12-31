"""Compare #112, #113 and short graph transfers. Optionally extract Nsight probes."""
import csv
import gzip
import sqlite3
import sys
from pathlib import Path
from statistics import median

from auto_regions import history, samples
from regions import extract, read


def timings(path):
    with path.open() as f:
        rows = list(csv.DictReader(line for line in f if line.startswith(("graph,", "join,"))))
    assert len(rows) == 1024
    return [int(r["elapsed_ns"]) for r in rows]


def probe(folder, name, launches=6, size=2048, output_size=None):
    wall = timings(folder / (name + ".csv"))
    traced = timings(folder / (name + ".log"))
    with sqlite3.connect((folder / (name + ".sqlite")).as_uri()+"?mode=ro", uri=True) as db:
        copies = db.execute("SELECT start,end,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start").fetchall()
        kernels = db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
        api = db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME k
            JOIN StringIds s ON s.id=k.nameId WHERE value LIKE 'cuMemcpyDtoHAsync%'
            ORDER BY start""").fetchall()
    assert len(api) == 1024 and len(kernels) == launches*1024 and len(copies) == 2053
    with gzip.open(folder / (name + "_profile.csv.gz"), "wt") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("trial elapsed_ns traced_ns kernel_ns h2d_ns d2h_ns gap_ns dtoh_api_ns read_gap_ns".split())
        for i in range(24, 1024):
            # Five additional weight uploads during the first call.
            h, d = copies[2*i+5:2*i+7]
            group = kernels[launches*i:launches*(i+1)]
            assert h[2:] == (1, size) and d[2:] == (2, size if output_size is None else output_size)
            assert h[1] <= group[0][0] < group[-1][1] <= d[0]
            w.writerow([i, wall[i], traced[i], sum(b-a for a, b in group),
                        h[1]-h[0], d[1]-d[0], group[0][0]-h[1], api[i][1]-api[i][0],
                        d[0]-group[-1][1]])


def summary(label, rows, cutoff=28):
    print(label, len(rows), {k: median(int(r[k]) for r in rows)
                            for k in rows[0] if k.endswith("_ns")},
          f">={cutoff}us", sum(int(r["elapsed_ns"]) >= cutoff*1000 for r in rows), file=sys.stderr)


def comparison(folder, previous, version_id, baseline="regions", base_id=112, previous_id=None):
    if previous_id is None:
        previous_id = version_id - 1

    def aggregate(path, suffixes=("", "2", "3")):
        runs = [dict(samples(path, "regions"+suffix)) for suffix in suffixes]
        for case, row in runs[0].items():
            assert all(run[case][1:4] == row[1:4] for run in runs), case
            yield case, (median(run[case][0] for run in runs), *row[1:4])

    base = dict(aggregate(history / baseline, ("",) if base_id == 112 else ("", "2", "3")))
    runs = [dict(aggregate(path)) for path in (history / previous, folder)]
    print(f"| Graph | K×N / M | Rows | µs #{base_id} / #{previous_id} / #{version_id} | "
          f"Saved vs #{base_id} / #{previous_id} | Launches | H2D / D2H bytes | Peak bytes |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    changes = {}
    for case, (old, peak, plan, trace) in base.items():
        graph, k, n, m, rows, _ = case
        assert all(run[case][1:] == (peak, plan, trace) for run in runs), case
        prev, now = [run[case][0] for run in runs]
        a, b = 1-now/old, 1-now/prev
        changes[case] = (a, b)
        print(f"| {graph} | {k}×{n} / {m} | {rows} | {old/1000:.3f} / {prev/1000:.3f} / {now/1000:.3f} "
              f"| {a:.2%} / {b:.2%} | {len(trace['kernels'].split())} | {trace['h2d']} / {trace['d2h']} | {peak} |")
    for version, values in zip((base_id, previous_id), zip(*changes.values())):
        print(version, sum(x > 0 for x in values), median(values), min(values), file=sys.stderr)
    return changes


def report(folder):
    comparison(folder, "auto-regions", 114)
    for name in ("before", "after"):
        summary(name, list(read(folder, name+"_profile")))
    controls = list(read(history / "short-graph", "controls"))
    for mode in "012":
        subset = [r for r in controls if r["mode"] == mode]
        summary(mode, subset)
        if mode == "0":
            for slow in (False, True):
                summary(("fast", "slow")[slow], [r for r in subset if (int(r["elapsed_ns"]) >= 28000) == slow])


if __name__ == "__main__":
    directory = history / "short-graph"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        extract(directory)
        for name in ("before", "after"):
            probe(directory, name)
    report(directory)
