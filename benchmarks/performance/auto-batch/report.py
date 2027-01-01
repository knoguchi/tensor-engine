"""Combine compare output and an optional single-iteration CUDA trace."""
import csv
import sqlite3
import sys


def report(log, trace=None):
    db = sqlite3.connect(trace) if trace else None
    if db:
        # One D2H per output after the timed region. No other readbacks.
        ends = iter(db.execute(
            "select start from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=2 order by start"
        ))
    previous = 0
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("separate,batch,k,n,mode,median_ns,metal_dispatches,mps_products,"
                    "peak_live_bytes,max_abs_error,cuda_kernels".split(","))
    with open(log, encoding="utf-8") as stream:
        for line in stream:
            if "batch," not in line:
                continue
            fields = line.strip().split("batch,", 1)[1].split(",")
            count = "NA"
            if db:
                first, *rest = [next(ends)[0] for _ in range(int(fields[1]))]
                count, = db.execute(
                    "select count(*) from CUPTI_ACTIVITY_KIND_KERNEL where start > ? and start < ?",
                    (previous, first)
                ).fetchone()
                assert count > 0
                previous = rest[-1]
            writer.writerow([*fields, count])
    if db:
        assert next(ends, None) is None
        db.close()


if __name__ == "__main__":
    report(*sys.argv[1:])
