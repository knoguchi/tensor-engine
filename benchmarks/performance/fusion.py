"""Join unprofiled timings with CUDA kernel activities from a separate run."""
import csv
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def key(row):
    return row["graph"], row["shape"], int(row["rows"]), int(row["fused"])


def extract(folder):
    # The trace sweep runs each case once, serially. A result download
    # terminates one call. Keep actual kernel names, including repeats.
    with sqlite3.connect((folder / "kernels.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        events = iter(db.execute("""
            SELECT start, value, 0 FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id
            UNION ALL
            SELECT start, NULL, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2
            ORDER BY 1
        """).fetchall())
    with (folder / "trace.log").open() as log, (folder / "kernels.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["graph", "shape", "rows", "fused", "output_bytes", "kernels"])
        for row in csv.DictReader(line for line in log if line.startswith(("graph,", "sum,", "map,", "silu,", "sigmoid,"))):
            names = []
            downloaded = 0
            for _, name, size in events:
                if name is None:
                    downloaded += size
                    assert downloaded <= int(row["output_bytes"])
                    if downloaded < int(row["output_bytes"]):
                        continue
                    writer.writerow([*key(row), downloaded, " ".join(names)])
                    break
                names.append(name)
            else:
                raise ValueError("missing result download")
        assert next(events, None) is None


def report(folder):
    samples = defaultdict(list)
    with (folder / "fusion.csv").open() as stream:
        for row in csv.DictReader(stream):
            samples[key(row)].append(row)
    cases = defaultdict(dict)
    with (folder / "kernels.csv").open() as stream:
        for step in csv.DictReader(stream):
            graph, shape, rows, fused = key(step)
            group = samples.pop(key(step))
            assert sorted(int(s["trial"]) for s in group) == list(range(1, 22))
            axes = list(map(int, shape.split("x")))
            size = 4 * rows * math.prod(axes)
            output = size if graph == "map" else size // axes[-1]
            peak = size + 4 * axes[-1] + (output if fused else size)
            assert int(step["output_bytes"]) == output
            for s in group:
                assert int(s["peak_bytes"]) == peak and int(s["output_bytes"]) == output
                assert math.isfinite(float(s["max_error"])) and int(s["elapsed_ns"]) > 0
            names = step["kernels"].split()
            if fused:
                assert len(names) == 1 and names[0].startswith("expression_")
            else:
                maps = 4 if graph == "map" else 2
                assert names[:maps] == ["elementwise_f32"] * maps
                assert [n.endswith("reduce_sum") for n in names[maps:]] == [True] * (graph != "map")
            us = median(int(s["elapsed_ns"]) for s in group) / 1000
            cases[graph, shape, rows][fused] = us, len(names), peak
    assert not samples and len(cases) == 30
    print("| Graph | Shape | Rows | Median µs | Time saved | Launches | Peak bytes |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for (graph, shape, rows), pair in cases.items():
        a, b = pair[0], pair[1]
        print(f"| {graph} | {shape} | {rows} | {a[0]:.3f} / {b[0]:.3f} | {1-b[0]/a[0]:.1%} "
              f"| {a[1]} / {b[1]} | {a[2]} / {b[2]} |")


if __name__ == "__main__":
    directory = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1
                 else Path(__file__).resolve().parent / "history/graph-pr94")
    if len(sys.argv) > 1:
        extract(directory)
    report(directory)
