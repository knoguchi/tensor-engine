"""Import three logs, or rebuild the paired comparison from saved trials."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).parent
machines = ("mac", "black", "vostro")
fields = ("machine rows state path trial requests elapsed_ns read_bytes weight_up "
          "index_bytes output_bytes staging_ns overlap_ns host_peak device_peak").split()


def write(name, header, rows):
    with (root / name).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


if len(sys.argv) > 1:
    trials = []
    for machine, name in zip(machines, sys.argv[1:], strict=True):
        log = Path(name).read_text()
        assert "test result: ok. 1 passed" in log
        for line in log.splitlines():
            if "stream253," in line:
                row = [machine] + line.split("stream253,")[1].split(",")
                trials.append(dict(zip(fields, row, strict=True)))
else:
    trials = read("trials.csv")

assert len(trials) == 378
result = []
for base in read("../device-weight-blocks/medians.csv"):
    if base["path"] != "device" or base["state"] == "cold":
        continue
    key = [base[k] for k in fields[:3]]
    row = [*key, int(base["ns"]), int(base["transfer_bytes"]), int(base["host_peak"]),
           int(base["device_peak"])]
    for path in ("serial", "pipeline"):
        samples = [t for t in trials if [t[k] for k in fields[:4]] == [*key, path]]
        assert sorted(int(t["trial"]) for t in samples) == list(range(1, 8))
        ratios = []
        for t in samples:
            n = int(t["requests"])
            assert n == 16
            for k in ("read_bytes", "weight_up", "output_bytes"):
                assert int(t[k]) == int(base[k]) * n
            assert int(t["index_bytes"]) == n * (int(base["index_up"]) + int(base["index_down"]))
            assert t["host_peak"] == base["host_peak"]
            assert int(t["device_peak"]) == int(base["device_peak"]) + int(t["rows"]) * (12 if path == "pipeline" else 8)
            overlap, stage = int(t["overlap_ns"]), int(t["staging_ns"])
            assert 0 <= overlap <= stage
            if path == "pipeline" and t["state"] != "warm":
                ratios.append(100 * overlap / stage)
            else:
                assert stage == 0
        ns = median(int(t["elapsed_ns"]) for t in samples) / n
        row.extend([ns, int(samples[0]["device_peak"])])
    row.extend([round(100 * (ns / row[i] - 1), 2) for i in (3, 7)])
    row.append(round(median(ratios), 2) if ratios else "")
    result.append(row)
assert len(result) == 27
if len(sys.argv) > 1:
    write("trials.csv", fields, [list(t.values()) for t in trials])
write("comparison.csv", ("machine rows state saved_ns transfer_bytes host_peak saved_device_peak "
                         "serial_ns serial_device_peak pipeline_ns pipeline_device_peak "
                         "vs_saved_pct vs_serial_pct staging_overlap_pct").split(), result)
