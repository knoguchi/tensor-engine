"""Compare grouped graph replay with saved ordinary workspace execution."""

import argparse
import csv
from pathlib import Path
import sqlite3

from grouped import ROWS
from grouped_chain import DEPTHS
from grouped_replay import extract, samples


def trace_graph(path, directory):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        launches = iter(db.execute("""
            SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value='cuGraphLaunch'
            ORDER BY r.start
        """).fetchall())
        kernels = iter(db.execute("""
            SELECT k.correlationId, k.graphNodeId, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName ORDER BY k.start
        """).fetchall())
        transfers = iter(db.execute("""
            SELECT copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start
        """).fetchall())
    copies = [next(transfers), next(transfers)]
    records = []
    for _ in range(2):
        if next(kernels)[2] != "split_q80":
            raise ValueError("missing bank conversion")
    for rows in ROWS:
        copies.extend((next(transfers), next(transfers)))
        for depth in DEPTHS:
            # Only setup runs outside the graph and downloads a status alone.
            if next(transfers) != (2, 4):
                raise ValueError("missing setup status")
            expected = ["quantize_q81", "q81_checked_ids", "q81_routes", "q81_grouped"]
            expected += ["pack_grouped_rows", "q81_grouped"] * (depth - 1)
            if rows >= 1024:
                expected[-1] = "q81_grouped_sum"
            else:
                expected.append("reduce_sum")
            for name in expected:
                if next(kernels)[1:] != (None, name):
                    raise ValueError("unexpected setup kernel")
            for i in range(6):
                launch, = next(launches)
                nodes = []
                for name in expected:
                    cid, node, actual = next(kernels)
                    if cid != launch or node is None or name != actual:
                        raise ValueError("kernel outside expected graph launch")
                    nodes.append(node)
                if i == 0:
                    original = nodes
                elif nodes != original:
                    raise ValueError("graph nodes changed on replay")
                copies.extend((next(transfers), next(transfers)))
                records.append((rows, depth, i, launch, nodes[0], len(nodes)))
    if any(next(it, None) for it in (launches, transfers, kernels)):
        raise ValueError("unexpected CUDA work")
    for file, header, data in [
        ("copies.csv", ("copy_kind", "bytes"), copies),
        ("launches.csv", ("rows", "stages", "iteration", "launch", "first_node", "kernels"), records),
    ]:
        with (directory / file).open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(data)
    extract(path, directory / "memory67.csv", setup_status=True)


def results(directory, baseline):
    old = dict(samples(baseline, baseline / "memory66.csv"))
    with (directory / "setup.csv").open() as f:
        setup = iter(list(csv.DictReader(f)))
    for key, (ms, count, peak, held) in samples(directory, directory / "memory67.csv"):
        previous, allocations, before, retained = old[key]
        row = next(setup)
        if (int(row["rows"]), int(row["stages"])) != key or count or allocations:
            raise ValueError("invalid setup or unexpected replay allocation")
        yield (*key, previous, ms, int(row["setup_ns"]) / 1e6, int(row["first_ns"]) / 1e6,
               before, peak, retained, held)
    if next(setup, None):
        raise ValueError("extra setup timing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.trace:
        trace_graph(args.trace, args.directory)
    print("| Rows | Stages | #66 ms | #67 ms | Change | Setup ms | First ms | Peak MiB | Held MiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r, n, a, b, setup, first, p, q, u, v in results(
        args.directory, Path(__file__).parent / "history/grouped-pr66"
    ):
        print(f"| {r} | {n} | {a:.3f} | {b:.3f} | {b/a-1:+.2%} | {setup:.3f} | {first:.3f} | "
              f"{p:.2f} → {q:.2f} | {u:.2f} → {v:.2f} |")
