"""Rebuild the per-host policy comparison from logs or saved samples."""
import csv
import sys
from pathlib import Path
from statistics import median

root = Path(__file__).parent
hosts = ("mac", "black", "vostro")
columns = ("host slots overlap_blocks policy selected trial elapsed_ns estimate_ns "
           "read_bytes upload_bytes download_bytes host_peak device_peak calls hits regenerated").split()
calibration = ("host read_start_ns read_block_ns upload_start_ns upload_block_ns lookup_ns "
               "compact_ns extra_partition_ns generate_block_ns").split()


def save(name, header, rows):
    with (root / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def load(name, header):
    with (root / name).open() as f:
        r = csv.reader(f)
        assert next(r) == header
        return list(r)


if len(sys.argv) > 1:
    costs, trials = [], []
    for host, name in zip(hosts, sys.argv[1:], strict=True):
        log = Path(name).read_text()
        assert "test result: ok. 1 passed" in log
        for line in log.splitlines():
            if "traffic255," in line:
                trials.append([host, *line.split("traffic255,")[1].split(",")])
            if "calibration255," in line:
                costs.append([host, *line.split("calibration255,")[1].split(",")])
else:
    costs = load("calibration.csv", calibration)
    trials = load("trials.csv", columns)

assert len(costs) == 3 and all(len(c) == len(calibration) for c in costs)
assert len(trials) == 2268 and all(len(t) == len(columns) for t in trials)
medians, comparison = [], []
for host in hosts:
    for slots in (4, 8, 16):
        for overlap in (0, 4, 8):
            key = [host, str(slots), str(overlap)]
            metrics = {}
            for policy in ("Auto", "Selected", "Regenerate", "Retain", "Full"):
                samples = [r for r in trials if r[:4] == key + [policy]]
                if (policy == "Retain" and slots < 8) or (policy == "Full" and slots < 16):
                    assert not samples
                    continue
                assert sorted(int(t[5]) for t in samples) == list(range(1, 22))
                chosen, = {r[4] for r in samples}
                assert policy == "Auto" or policy == chosen
                for sample in samples:
                    ns, _, read, up, down, cpu, gpu, calls, hits, regenerated = map(int, sample[6:])
                    assert ns > 0 and up + down >= 257 * 128 * 4
                    assert hits == (overlap if chosen == "Retain" else 0)
                    assert regenerated == (8 if chosen == "Regenerate" else 0)
                    assert read == {"Full": 16, "Regenerate": 0}.get(chosen, 8 - overlap) * 65536
                    assert cpu <= (slots + 8) * 65536
                values = [median(map(int, v)) for v in zip(*(r[6:] for r in samples))]
                metrics[policy] = [chosen, *values, values[3] + values[4]]
                medians.append([*key, policy, *metrics[policy]])
            auto = metrics.pop("Auto")
            best = min(metrics, key=lambda p: metrics[p][1])
            comparison.append([host, slots*64, overlap*100//8, auto[0], auto[1], best,
                               metrics[best][1], round((auto[1]/metrics[best][1]-1)*100, 2),
                               auto[3], auto[-1], auto[6], auto[7]])
if len(sys.argv) > 1:
    save("trials.csv", columns, trials)
    save("calibration.csv", calibration, costs)
save("medians.csv", columns[:5]+columns[6:]+["transfer_bytes"], medians)
save("comparison.csv", ("host weight_kib reuse_pct auto_choice auto_ns fastest_fixed fixed_ns "
                        "elapsed_delta_pct read_bytes transfer_bytes host_peak device_peak").split(), comparison)
