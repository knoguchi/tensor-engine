"""Compare repeated CUDA DeviceSession calls with a captured Float32 DAG."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

from grouped import ROWS
from grouped_download import intersect, union
from grouped_eviction import HISTORY, SKEW
from grouped_pipeline import MIB

BASE = 33 * MIB + 2052
LIMITS = [BASE + r * 4096 for r in (0, *ROWS)]
MODES = ("session", "pipeline")


def duration(intervals):
    return sum(b - a for a, b in intervals)


def extract(db_path, dest, mode, visits):
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        copies = db.execute("""
            SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind IN (1, 2) AND bytes>=262144 ORDER BY correlationId
        """).fetchall()
        kernels = db.execute("""
            SELECT start,end,graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start
        """).fetchall()
        calls = dict(db.execute("""
            SELECT s.value,count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId=s.id GROUP BY s.value
        """))
        live, pool = db.execute("""
            SELECT max(localMemoryPoolUtilizedSize),max(localMemoryPoolSize)
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE localMemoryPoolAddress IS NOT NULL
        """).fetchone()
    # Exclude the single W upload. Bias and scalar copies are below the filter.
    x = [(a, b, n) for a, b, n, k in copies if k == 1]
    y = [(a, b, n) for a, b, n, k in copies if k == 2]
    if x.pop(0 if mode == "pipeline" else 1)[2] != MIB:
        raise ValueError("expected one shared weight upload")
    count = 6 * len(visits)
    captured = mode == "pipeline"
    if len(kernels) != 5 * count or any((node is not None) != captured for _, _, node in kernels):
        raise ValueError("expected five operations per visit on the selected path")
    launches = calls.get("cuGraphLaunch", 0)
    graphs = calls.get("cuGraphInstantiateWithFlags", 0)
    if launches != count * captured:
        raise ValueError("unexpected CUDA graph launch count")
    active = union((a, b) for a, b, _ in kernels)
    both = list(intersect(union((a, b) for a, b, _ in x), active))
    with dest.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "iteration", "up_ns", "down_ns", "up_kernel_ns",
                         "down_kernel_ns", "all_ns", "live", "pool", "graphs", "launches"))
        for i, (r, (a, b, n), (c, d, m)) in enumerate(zip(visits * 6, x, y, strict=True)):
            if n != r * 2048 or m != n:
                raise ValueError("unexpected transfer size")
            writer.writerow((r, i // len(visits), b-a, d-c,
                             duration(intersect([(a, b)], active)),
                             duration(intersect([(c, d)], active)),
                             duration(intersect([(c, d)], both)), live, pool, graphs, launches))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(folder, mode, budget, visits):
    runs = read(folder / f"{mode}.csv")
    trace = read(folder / f"{mode}-trace.csv")
    if [(r["mode"], int(r["iteration"])) for r in runs] != [(mode, i) for i in range(6)]:
        raise ValueError("invalid timing cycles")
    if [(int(r["rows"]), int(r["iteration"])) for r in trace] != [
            (n, i) for i in range(6) for n in visits]:
        raise ValueError("invalid visit order")
    warm = [r for r in trace if int(r["iteration"])]
    for r in warm:
        if not (0 <= int(r["all_ns"]) <= int(r["down_kernel_ns"]) <= int(r["down_ns"])
                and 0 <= int(r["up_kernel_ns"]) <= int(r["up_ns"])):
            raise ValueError("invalid transfer intervals")
    def total(key):
        return sum(int(r[key]) for r in warm)
    graphs, live, pool, launches = (int(trace[0][k]) for k in ("graphs", "live", "pool", "launches"))
    if live > budget + 4 or launches != (len(trace) if mode == "pipeline" else 0):
        raise ValueError("invalid live memory or launch count")
    for r in runs:
        if int(r["graphs"]) != graphs or (mode == "pipeline" and int(r["planned_bytes"]) + 4 != live):
            raise ValueError("runtime and trace disagree")
    first = (int(runs[0]["init_ns"]) + int(runs[0]["elapsed_ns"])) / 1e6
    return (median(int(r["elapsed_ns"]) for r in runs[1:]) / 1e6, first, graphs,
            total("up_kernel_ns") / total("up_ns"), total("down_kernel_ns") / total("down_ns"),
            total("all_ns") / total("down_ns"), live / MIB, pool / MIB,
            int(runs[0]["pinned_bytes"]) / MIB)


def compare(root, traces=None):
    for name, visits in (("uniform", ROWS), ("skew", SKEW)):
        for budget in LIMITS:
            path = Path(name) / str(budget)
            for mode in MODES:
                if traces:
                    extract(traces / path / f"{mode}.sqlite", root / path / f"{mode}-trace.csv", mode, visits)
                yield name, budget, mode, summarize(root / path, mode, budget, visits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HISTORY / "graph-pr77")
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    print("| Order | Budget B | Path | Warm ms | First ms | Graphs | H2D | D2H | All three | Live MiB | Pool MiB | Pinned MiB |")
    print("| --- | ---: | --- |" + " ---: |" * 9)
    for name, budget, mode, data in compare(args.directory, args.traces):
        t, first, graphs, up, down, triple, live, pool, pinned = data
        print(f"| {name} | {budget} | {mode} | {t:.3f} | {first:.3f} | {graphs} | {up:.1%} | "
              f"{down:.1%} | {triple:.1%} | {live:.2f} | {pool:g} | {pinned:g} |")
