"""Pool equally loaded batches without counting the gaps between runs."""
import csv
import gzip
import sys
from collections import defaultdict

groups = defaultdict(list)
for path in sys.argv[1:]:
    batches = defaultdict(list)
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for row in csv.DictReader(f):
            if int(row["trial"]) >= 2:
                key = tuple(int(row[k]) for k in ("m", "k", "n", "budget", "sessions", "probe"))
                assert key[-1] == int(row["cpu"])
                batches[key].append((int(row["start"]), int(row["end"])))
    assert len(batches) == 108
    for key, batch in batches.items():
        assert len(batch) == key[-2]*9
        times = groups[key]
        shift = max(times, default=0) - min(a for a, b in batch)
        for a, b in batch:
            assert a < b
            times.extend((a+shift, b+shift))
for key, times in groups.items():
    print("load", *key, *times)
