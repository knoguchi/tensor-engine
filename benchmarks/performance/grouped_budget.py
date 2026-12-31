"""Measure budgeted grouped graph caches, including the cost of every miss."""

import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median

from grouped import ROWS
from grouped_cache import load, visits
from grouped_chain import DEPTHS
from grouped_pipeline import MIB

BUDGETS = (181 * MIB, 190 * MIB, 204497919, 204497920, 256 * MIB)
SHARED = 34 * MIB + 4  # two immutable banks and the sticky status word


def extract(path, out, *, sequence=None, reuse=False):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        calls = db.execute("""
            SELECT r.correlationId, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId
            WHERE s.value IN ('cuGraphLaunch','cuGraphInstantiateWithFlags')
            ORDER BY r.start
        """).fetchall()
        usage = db.execute("""
            SELECT correlationId, memoryOperationType, bytes,
                   localMemoryPoolUtilizedSize, localMemoryPoolSize
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE localMemoryPoolAddress IS NOT NULL
            ORDER BY correlationId
        """).fetchall()
        # A miss may return the warmup without launching a graph. The
        # final F32 download still marks every visit, excluding status reads.
        outputs = db.execute("""
            SELECT correlationId, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=2 AND bytes>4 ORDER BY correlationId
        """).fetchall()
        kernels = db.execute("""
            SELECT correlationId, graphNodeId IS NOT NULL FROM CUPTI_ACTIVITY_KIND_KERNEL
            ORDER BY correlationId
        """).fetchall()
    live = peak = reserved = 0
    events = iter(usage)
    event = next(events)
    records = []
    # Two bank conversions precede the first pipeline.
    if len(kernels) < 2 or any(graph for _, graph in kernels[:2]):
        raise ValueError("missing bank setup")
    k = 2
    c = 0
    cases = visits() if sequence is None else sequence
    for (end, size), (rows, depth, iteration) in zip(outputs, cases, strict=True):
        if size != rows * 512 * 4:
            raise ValueError("unexpected output size")
        count = launches = direct = nodes = 0
        while c < len(calls) and calls[c][0] < end:
            if calls[c][1] == "cuGraphLaunch":
                launches += 1
            else:
                count += 1
            c += 1
        while k < len(kernels) and kernels[k][0] < end:
            if kernels[k][1]:
                nodes += 1
            else:
                direct += 1
            k += 1
        expected = 2 * depth + 2 + int(rows < 1024)
        if direct != expected * bool(count) or nodes != expected * launches:
            raise ValueError("unexpected warmup or graph node count")
        if launches != int(not (reuse and count)):
            raise ValueError("unexpected replay count")
        while event and event[0] < end:
            _, op, size, used, capacity = event
            if op == 0:
                live += size
            if used != live or op not in (0, 1):
                raise ValueError("pool accounting mismatch")
            peak = max(peak, used)
            reserved = max(reserved, capacity)
            if op:
                live -= size
            event = next(events, None)
        records.append((rows, depth, iteration, count, live, peak, reserved))
    if c != len(calls) or k != len(kernels) or any(e[1] == 0 for e in usage if e[0] > end):
        raise ValueError("incomplete trace or extra work")
    with out.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("rows", "stages", "iteration", "graphs", "live", "peak", "reserved"))
        writer.writerows(records)


def report(directory, budget=None, *, sequence=None):
    times = load(directory / "cache.csv", sequence=sequence)
    if budget is None:
        with (directory / "pool.csv").open() as f:
            pool = list(csv.DictReader(f))[-1]
        cold, warm, peak, reserved = (int(pool[k]) for k in
                                      ("cold", "warm", "peak_bytes", "reserved_bytes"))
    else:
        trace = load(directory / "budget.csv", sequence=sequence)
        cold = warm = 0
        for (_, _, i, prep, _, size), (_, _, _, graphs, live, peak, reserved) in zip(times, trace, strict=True):
            if live != size + SHARED or peak > budget + SHARED:
                raise ValueError("cache bytes or budget mismatch")
            if i:
                if graphs != int(prep > 0):
                    raise ValueError("unexpected warm graph creation")
                warm += graphs
            else:
                cold += graphs
    if budget is None and directory.name == "grouped-pr69":
        scratch = {0}
    else:
        with (directory / "reserve.csv").open() as f:
            reader = csv.DictReader(f)
            key = "planned_bytes" if "planned_bytes" in reader.fieldnames else "scratch_bytes"
            scratch = {int(r[key]) for r in reader}
    if len(scratch) != 1:
        raise ValueError("inconsistent planning mode")
    initial = sum(r[3] for r in times if not r[2]) / 1e6
    cycles = [median(sum(r[3] + r[4] for r in times if r[1:3] == (n, i))
                     for i in range(1, 6)) / 1e6 for n in DEPTHS]
    hits = sum(1 for r in times if r[2] and not r[3])
    return (initial, cold, warm, hits, *cycles, (peak - SHARED) / MIB,
            peak / MIB, reserved / MIB, scratch.pop())


def breakdown(directory):
    times = load(directory / "cache.csv")
    for depth in DEPTHS:
        for rows in ROWS:
            samples = [r for r in times if r[:2] == (rows, depth)]
            yield (rows, depth, samples[0][3] / 1e6,
                   median(r[3] + r[4] for r in samples[1:]) / 1e6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--traces", type=Path, help="parent of per-budget cache.sqlite exports")
    args = parser.parse_args()
    history = Path(__file__).parent / "history"
    cases = [("#69", history / "grouped-pr69", None), ("#70", history / "grouped-pr70", None)]
    for b in BUDGETS:
        folder = args.directory / str(b)
        if args.traces:
            extract(args.traces / str(b) / "cache.sqlite", folder / "budget.csv")
        cases.append((str(b), folder, b))
    print("| Case | Policy | Init ms | Graphs cold / warm | Hits | 2 stages ms | 4 stages ms | 8 stages ms | Cache MiB | Live MiB | Reserved MiB |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, folder, budget in cases:
        t, c, w, h, x, y, z, held, live, reserved, scratch = report(folder, budget)
        mode = "reserve" if scratch else "dynamic"
        print(f"| {name} | {mode} | {t:.3f} | {c} / {w} | {h}/75 | {x:.3f} | {y:.3f} | {z:.3f} | "
              f"{held:.2f} | {live:.2f} | {reserved:g} |")
    print("\n| Rows | Stages | " + " | ".join(name for name, _, _ in cases) + " |")
    print("| ---: | ---: |" + " ---: |" * len(cases))
    for group in zip(*(breakdown(p) for _, p, _ in cases), strict=True):
        print(f"| {group[0][0]} | {group[0][1]} | " + " | ".join(f"{v[3]:.3f}" for v in group) + " |")
