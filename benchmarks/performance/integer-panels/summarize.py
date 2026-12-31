"""Check counters and compare medians for identical shapes and budgets."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

def load(mode):
    groups = defaultdict(list)
    for suffix in ("", "-large"):
        with Path(__file__).with_name(mode + suffix + ".csv").open() as source:
            for r in csv.DictReader(source):
                key = (r["dtype"], *(int(r[k]) for k in ("m", "k", "n", "budget")))
                _, m, k, n, budget = key
                assert int(r["matched"]) == m*n
                assert int(r["peak_device"]) <= budget
                if mode == "base":
                    assert all(int(r[c]) == 0 for c in ("h2d", "d2h", "peak_device"))
                else:
                    word = int(r["weight_bytes"]) // (k*n)
                    assert int(r["h2d"]) >= word * (k*n + m*k)
                    assert int(r["d2h"]) == m*n*24
                groups[key].append(r)
    return groups

before, after = load("base"), load("panel")
assert before.keys() == after.keys()
print("dtype,m,k,n,budget,trials,base_us,panel_us,speedup,h2d,d2h,peak_device,peak_host_scratch")
for key, rows in after.items():
    ref = before[key]
    assert len(rows) == len(ref)
    times = [median(int(r["ns"]) for r in group) for group in (ref,rows)]
    stats = [max(int(r[k]) for r in rows) for k in ("h2d","d2h","peak_device","peak_host_scratch")]
    print(*key,len(rows),*(t/1000 for t in times),round(times[0]/times[1],3),*stats,sep=",")
