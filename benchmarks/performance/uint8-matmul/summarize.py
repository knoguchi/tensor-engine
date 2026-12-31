"""Print one line per shape from the paired CUDA benchmark."""
import csv
import statistics
import sys
from collections import defaultdict

groups = defaultdict(lambda: defaultdict(list))
with open(sys.argv[1] if len(sys.argv) > 1 else "black.csv") as source:
    for row in csv.DictReader(source):
        key = tuple(int(row[name]) for name in ("rows", "k", "n"))
        groups[key][row["mode"]].append(row)

print("rows,k,n,explicit_us,fused_us,time_change_pct,h2d,d2h,explicit_peak,fused_peak,max_abs,max_scaled,unequal")
for shape, modes in groups.items():
    a, b = modes["explicit"], modes["fused"]
    assert [v["pair"] for v in a] == [v["pair"] for v in b]
    times = [statistics.median(int(v["ns"]) for v in mode) / 1000 for mode in (a, b)]
    transfers = { (v["h2d_bytes"], v["d2h_bytes"]) for v in a+b }
    assert len(transfers) == 1
    peaks = [max(int(v["peak_bytes"]) for v in mode) for mode in (a, b)]
    errors = [max(float(v[k]) for v in b) for k in ("max_abs", "max_scaled", "unequal")]
    print(*shape, *(round(t, 3) for t in times), round(100*(times[1]/times[0]-1), 2),
          *transfers.pop(), *peaks, *errors, sep=",")
