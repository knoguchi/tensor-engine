"""Match CUPTI GPU timestamps to synchronized model calls on the same clock."""
import bisect
import csv
from pathlib import Path
import sys


def collect(directory):
    with (directory / "trace-samples.csv").open() as f:
        calls = list(csv.DictReader(f))
    with (directory / "trace-calls").open() as f:
        spans = list(csv.reader(f))[-len(calls):]
    if len(spans) != len(calls):
        raise ValueError("missing model calls")
    starts = [int(row[2]) for row in spans]
    counts = [dict(kernels=0, h2d=0, d2h=0, d2d=0) for _ in spans]
    with (directory / "events").open() as f:
        for row in csv.reader(f):
            if len(row) != 4:
                raise ValueError("CUPTI dropped events")
            start, end, kind, size = map(int, row)
            i = bisect.bisect_right(starts, (start + end) // 2) - 1
            if i < 0 or (start + end) // 2 > int(spans[i][3]):
                continue
            if kind == 0:
                counts[i]["kernels"] += 1
            else:
                counts[i][{1:"h2d", 2:"d2h", 8:"d2d"}[kind]] += size
    for call, span, stats in zip(calls, spans, counts):
        if call["trial"] == "-1":
            continue
        if int(span[3])-int(span[2]) != int(call["elapsed_ns"]):
            raise ValueError("mismatched model call")
        if not stats["kernels"] or not stats["h2d"] or not stats["d2h"]:
            raise ValueError(f"missing GPU activity for {call}")
        yield call["length"], call["step"], *stats.values()


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["length","step","kernels","h2d","d2h","d2d"])
    writer.writerows(collect(Path(sys.argv[1])))
