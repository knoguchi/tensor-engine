"""Import three independent runs or regenerate medians from the saved trials."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).parent
header = ("machine,rows,state,path,trial,ns,read_bytes,hits,evictions,weight_up,"
          "index_up,index_down,output_bytes,host_peak,device_peak").split(",")
machines = ["mac", "black", "vostro"]
raw = root / "trials.csv"


def write(path, names, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(rows)


if len(sys.argv) > 1:
    data = []
    for machine, name in zip(machines, sys.argv[1:], strict=True):
        log = Path(name).read_text()
        assert "test result: ok. 1 passed" in log and "checks,cancel,retry,ok" in log
        data.extend([machine, *line.split(",")[1:]] for line in log.splitlines()
                    if line.startswith("cache252,"))
else:
    with raw.open() as f:
        reader = csv.reader(f)
        assert next(reader) == header
        data = list(reader)

groups = defaultdict(list)
for row in data:
    assert len(row) == len(header)
    groups[tuple(row[:4])].append(list(map(int, row[4:])))
summary = []
for machine in machines:
    for size in ("32", "512", "2048"):
        for state, reuse in dict(cold=0, warm=8, half=4, replace=0).items():
            for path in ("host", "device"):
                key = machine, size, state, path
                trials = groups.pop(key)
                assert sorted(t[0] for t in trials) == list(range(1, 8))
                hits = reuse if path == "device" else 0
                for trial in trials:
                    assert trial[2] == (8 - reuse) * 65536
                    assert trial[3] == hits and trial[5] == (8 - hits) * 65536
                    assert trial[8] == int(size) * 512
                values = [median(col) for col in zip(*trials)][1:]
                summary.append([*key, *values, hits / 8, sum(values[4:8])])
assert not groups
if len(sys.argv) > 1:
    write(raw, header, data)
write(root / "medians.csv", header[:4] + header[5:] + ["device_hit_rate", "transfer_bytes"], summary)
