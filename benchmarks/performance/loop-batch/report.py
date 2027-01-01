"""Summarize the C API loop benchmark and optional CUDA trace."""

import csv
import re
import sqlite3
import sys


def report(log, trace=None):
    if trace:
        db = sqlite3.connect(trace)
        copies = iter(db.execute(
            "SELECT end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 ORDER BY end"
        ))
    previous = 0
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("steps,k,n,mode,first_ns,median_ns,peak_device_bytes,max_abs_error,"
                    "metal_dispatches,mps_products,cuda_kernels,cuda_strided_map,cuda_elementwise,"
                    "cuda_product".split(","))
    with open(log, encoding="utf-8") as stream:
        for line in stream:
            if "loop," not in line:
                continue
            fields = line.strip().split("loop,", 1)[1].split(",")
            steps, _, n = map(int, fields[:3])
            if trace:
                # Each step contributes exactly one host sample, in order.
                for _ in range(steps):
                    end, size = next(copies)
                    assert size == n * 4
                counts = dict(db.execute(
                    "SELECT value, count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL "
                    "JOIN StringIds ON id=shortName WHERE start > ? AND start < ? GROUP BY value",
                    (previous, end)
                ))
                previous = end
                total = sum(counts.values())
                slices = counts.get("strided_map", 0)
                adds = counts.get("elementwise_f32", 0)
                products = total - slices - adds
                assert products == (steps if fields[3] == "step" else 1), counts
                writer.writerow([*fields, "NA", "NA", total, slices, adds, products])
            else:
                trace_line = next(stream)
                calls, dispatches, products = map(int, re.search(
                    r"calls=(\d+),dispatches=(\d+),.*mps_products=(\d+)", trace_line
                ).groups())
                assert calls == 14 * (steps if fields[3] == "step" else 1)
                assert dispatches % 14 == products % 14 == 0
                writer.writerow([*fields, dispatches // 14, products // 14, *(["NA"] * 4)])
    if trace:
        assert next(copies, None) is None
        db.close()


if __name__ == "__main__":
    report(*sys.argv[1:])
