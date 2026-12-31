"""Compare the first and steady calls to the saved #130 measurements."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from tile_cost import history
from tile_pipeline import intervals, trace


def read(folder, baseline=False):
    metrics = {}
    times = defaultdict(list)
    for run in (1, 2, 3):
        path = folder / f"tiles{run}.csv"
        samples = defaultdict(dict)
        with (path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
            for row in csv.DictReader(f):
                key = tuple(int(row[k]) for k in ("k", "n", "m", "budget"))
                k, n, m, budget = key
                trial = int(row["trial"])
                assert trial not in samples[key] and float(row["error"]) == 0
                samples[key][trial] = int(row["ns"])
                values = tuple(int(row[k]) for k in ("cpu_rows", "h2d", "d2h", "peak", "host_peak"))
                cpu, up, down, peak, host = values
                assert 0 <= cpu < m and 0 < peak <= budget
                assert up >= 4*k*(m-cpu+n) and down == 4*n*(m-cpu)
                assert host == (4*k*n if cpu >= 12 else 0)
                assert int(row["starts"]) == (cpu > 0)
                assert int(row["packs"]) == (host > 0)
                assert int(row["hits"]) == (trial if host else 0)
                phase = (key, trial > 0)
                assert metrics.setdefault(phase, values) == values
                if baseline and trial == 2:
                    # #130 used the same split throughout and saved call 0
                    # in cold_ns alongside the counters from that call.
                    samples[key][0] = int(row["cold_ns"])
                    metrics[key, False] = values
        for key, trials in samples.items():
            assert set(trials) == set(range(11)) - ({1} if baseline else set())
            times[key, False].append(trials[0])
            times[key, True].append(median(trials[i] for i in range(2, 11)))
    assert len(times) == 36 and all(len(v) == 3 for v in times.values())

    events = trace(folder, "reuse" if baseline else "phase")
    active = defaultdict(list)
    for key in samples:
        for trial in range(4):
            phase = (key, trial > 0)
            _, up, down, _, _ = metrics[phase]
            batch = []
            sent = received = 0
            while received < down:
                event = next(events)
                batch.append(event)
                if event[2] == 1:
                    sent += event[3]
                if event[2] == 2:
                    received += event[3]
            assert (sent, received) == (up, down)
            if trial != 1:
                active[phase].append(intervals(batch)[1])
    assert next(events, None) is None
    return {p: (median(times[p])/1e6, *metrics[p], median(active[p])) for p in times}


def report(folder):
    old = read(history / "reused-worker", True)
    new = read(folder)
    assert old.keys() == new.keys()
    for warm, title in enumerate(("First call", "Repeated calls")):
        print(f"\n### {title}\n")
        print("| K×N | M | Budget MiB | Time ms | Saved | CPU % | H2D MiB | D2H MiB | GPU peak MiB | Panels MiB | Kernel active % |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in sorted(old):
            (k, n, m, budget), phase = p
            if phase != warm:
                continue
            a, b = old[p], new[p]
            cells = [f"{a[0]:.3f} / {b[0]:.3f}", f"{100*(1-b[0]/a[0]):.2f}%"]
            for i in range(1, 6):
                factor = 100/m if i == 1 else 1/2**20
                cells.append(" / ".join(f"{v*factor:.4f}".rstrip("0").rstrip(".")
                                        for v in dict.fromkeys((a[i], b[i]))))
            cells.append(f"{a[6]:.2f} / {b[6]:.2f}")
            print(f"| {k}×{n} | {m} | {budget/2**20:g} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else history / "matmul-setup")
