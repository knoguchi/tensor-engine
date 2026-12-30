"""Replay large CUDA readbacks and compare their host and device intervals."""
import csv
import gzip
import sqlite3
import sys
from pathlib import Path
from statistics import median

from regions import extract, read
from short_graph import comparison, history, timings


def profile(folder, name, chunks, writer):
    full = name[-1].isdigit()
    if full:
        with (folder / (name + ".log")).open() as log:
            traced = [int(line.split(",")[9]) for line in log
                      if line.startswith("join,128,512,512,512,1,")]
        assert len(traced) == 21
        wall = [""] * 21
    else:
        wall = timings(folder / (name + ".csv"))
        traced = timings(folder / (name + ".log"))
    with sqlite3.connect((folder / (name + ".sqlite")).as_uri()+"?mode=ro", uri=True) as db:
        copies = db.execute("""SELECT start,end,copyKind,bytes,correlationId
            FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start""").fetchall()
        kernels = db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
        api = db.execute("""SELECT start,end,value,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME k
            JOIN StringIds s ON s.id=k.nameId ORDER BY start""").fetchall()
    lookup = {row[3]: i for i, row in enumerate(api) if "cuMemcpyDtoH" in row[2]}
    stride = chunks + 1
    if full:
        # This upload/download pair also occurs at other shapes. Follow
        # the measured sweep order up to the first retained target call.
        start = 0
        with (folder / (name + ".log")).open() as log:
            for r in csv.DictReader(line for line in log if line.startswith(("graph,", "fork,", "join,"))):
                if r["trial"] != "1":
                    continue
                if (r["graph"], r["k"], r["n"], r["rows"]) == ("join", "128", "512", "512"):
                    break
                start += 5 + 25 * (3 if r["graph"] == "fork" else 2)
        start += 5 + 4*stride
        kernels = [k for k in kernels if copies[start][1] <= k[0] <= copies[start+41][0]]
        assert len(kernels) == 21*8
        indices = range(21)
    else:
        assert len(kernels) == 8192 and len(copies) == 5 + 1024*stride
        start = 5
        indices = range(24, 1024)
    for i in indices:
        upload, *downloads = copies[start+i*stride:start+(i+1)*stride]
        assert upload[2:4] == (1, 262144)
        group = kernels[8*i:8*i+8]
        assert upload[1] <= group[0][0] < group[-1][1] <= downloads[0][0]
        overlap = 0
        for j, (begin, end, kind, size, correlation) in enumerate(downloads):
            assert (kind, size) == (2, 1048576//chunks)
            pos = lookup[correlation]
            assert api[pos+1][2] == "cuStreamSynchronize"
            if j:
                # The previous chunk is copied on the CPU between these API calls.
                overlap += max(0, min(end, api[pos+1][0])-max(begin, api[pos][1]))
        assert api[pos+2][2] == "cuCtxSetCurrent"
        tail = api[pos+2][0]-api[pos+1][1]
        writer.writerow([name, i, wall[i], traced[i], sum(b-a for a,b in group),
                         group[-1][1]-group[0][0], upload[1]-upload[0], chunks,
                         sum(b-a for a,b,*_ in downloads), overlap, tail])


def collect(folder):
    extract(folder)
    with gzip.open(folder / "profiles.csv.gz", "wt") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("version trial elapsed_ns traced_ns kernel_ns span_ns h2d_ns "
                         "chunks d2h_ns overlap_ns tail_ns").split())
        for name in ("prior", "before", "after", "prior1", "before1", "before2", "prior2"):
            profile(folder, name, 4 if name == "after" else 1, writer)
    with gzip.open(folder / "chunks.csv.gz", "wt") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["kib", "trial", "elapsed_ns"])
        for size in (128, 256, 512):
            values = timings(folder / f"c{size}.csv")
            writer.writerows([size, i, values[i]] for i in range(24, 1024))


def report(folder):
    changes = comparison(folder, "wide-join", 119, "fork-graph", 117)
    affected = [b for (_, _, n, m, rows, _), (_, b) in changes.items()
                if any(524288 <= 4*width*rows <= 1048576 for width in (n, m))]
    print("Eligible", len(affected), sum(x > 0 for x in affected),
          median(affected), min(affected), file=sys.stderr)
    records = list(read(folder, "profiles"))
    for name in ("prior", "before", "after"):
        rows = [r for r in records if r["version"] == name]
        assert len(rows) == 1000
        print(name, {k: median(int(r[k]) for r in rows)
                     for k in rows[0] if k.endswith("_ns")}, file=sys.stderr)
        rows.sort(key=lambda r: int(r["traced_ns"]))
        for subset in (rows[:250], rows[-250:]):
            print(name, [median(int(r[k]) for r in subset)
                         for k in ("traced_ns", "span_ns", "d2h_ns", "tail_ns")], file=sys.stderr)
    for name in ("prior1", "before1", "before2", "prior2"):
        rows = [r for r in records if r["version"] == name]
        assert len(rows) == 21
        print(name, [median(int(r[k]) for r in rows)
                     for k in ("traced_ns", "kernel_ns", "span_ns", "h2d_ns", "d2h_ns", "tail_ns")],
              file=sys.stderr)
    controls = list(read(folder, "chunks"))
    for size in ("128", "256", "512"):
        values = [int(r["elapsed_ns"]) for r in controls if r["kib"] == size]
        assert len(values) == 1000
        print(size, median(values), file=sys.stderr)


if __name__ == "__main__":
    directory = history / "large-join"
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1]).resolve()
        collect(directory)
    report(directory)
