"""Import independent test logs or regenerate comparison.csv from trials.csv."""
import csv
import sys
from statistics import median
from pathlib import Path

root = Path(__file__).parent
hosts = ["mac", "black", "vostro"]
columns = ("host rows slots path trial calls elapsed_ns read_bytes up_bytes "
           "down_bytes host_peak device_peak").split()


def save(file, header, data):
    with (root / file).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(data)


if len(sys.argv) > 1:
    data = []
    for host, name in zip(hosts, sys.argv[1:], strict=True):
        log = Path(name).read_text()
        assert "test result: ok. 1 passed" in log
        for line in log.splitlines():
            if "partition254," in line:
                data.append([host, *line.split("partition254,")[1].split(",")])
else:
    with (root / "trials.csv").open() as stream:
        reader = csv.reader(stream)
        assert next(reader) == columns
        data = list(reader)

assert len(data) == 240
summary = []
for host in hosts:
    for rows in (97, 513):
        for slots in (1, 4, 9, 17):
            key = [host, str(rows), str(slots)]
            pair = []
            for path in ("chunks", "partition"):
                trials = [list(map(int, row[4:])) for row in data if row[:4] == key + [path]]
                assert sorted(t[0] for t in trials) == [1, 2, 3, 4, 5]
                for _, calls, ns, read, up, down, cpu, gpu in trials:
                    assert cpu <= slots * 65536 and ns > 0
                    if path == "partition":
                        assert calls == (17 + slots - 1) // slots
                        assert read == up == 17 * 65536
                        assert down == 512 * rows + 72 + (4 * calls if calls > 1 else 0)
                    else:
                        assert calls == (1 if slots == 17 else (rows + slots - 1) // slots)
                calls, ns, read, up, down, cpu, gpu = map(median, zip(*[t[1:] for t in trials]))
                pair.append([calls, ns, read, up + down, cpu, gpu])
            a, b = pair
            summary.append([host, rows, slots * 65536, *a, *b, round(a[1] / b[1], 3),
                            round(100 * (b[3] / a[3] - 1), 2), b[5] - a[5]])
if len(sys.argv) > 1:
    save("trials.csv", columns, data)
fields = "calls elapsed_ns read_bytes transfer_bytes host_peak device_peak".split()
save("comparison.csv", ["host", "rows", "weight_budget"] +
     [f"{path}_{k}" for path in ("chunks", "partition") for k in fields] +
     ["speedup", "transfer_delta_pct", "device_peak_delta_bytes"], summary)
