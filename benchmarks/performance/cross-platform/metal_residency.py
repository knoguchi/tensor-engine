"""Compare saved #180 outputs and timings with a traced Metal run."""

import csv
import sys
from pathlib import Path

from metal_metrics import errors, timings

here = Path(__file__).parent
old, new, trace = map(Path, sys.argv[1:])


def counters(path, trials):
    events = [
        {
            key: int(value)
            for key, value in (part.split("=") for part in line.split(",")[1:])
        }
        for line in path.read_text().splitlines()
        if line.startswith("metal,")
    ]
    assert len(events) == 1 + trials * 4
    wind = events[0]
    runs = 11  # warm-up and ten timed trajectories
    assert wind["calls"] == runs * 256 and wind["dispatches"] % runs == 0
    # The first run also uploads the shared map and scalar. Report the
    # measured warm run with the initial 9 x 96 x 256 Float32 field only.
    initial = 9 * 96 * 256 * 4
    assert wind["device_up"] == runs * initial + initial + 36
    assert wind["device_down"] == runs * 32 * initial
    result = {
        "wind": (wind["dispatches"] // runs, initial, 32 * initial, wind["device_peak"])
    }
    for i in range(1, len(events), 4):
        stages = events[i : i + 4]
        assert all(s["calls"] == 1200 for s in stages)
        # Pool counters cover the whole device. Each model released at
        # the end of the trajectory sees the same final snapshot.
        (memory,) = {
            (s["device_up"], s["device_down"], s["device_peak"]) for s in stages
        }
        stats = (sum(s["dispatches"] for s in stages), *memory)
        previous = result.setdefault("weather", stats)
        assert previous == stats
    return result


before = counters(here / "metal-180-memory.txt", 1)
after = counters(trace, 3)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "case",
        "revision",
        "median_ms",
        "time_saved_pct",
        "dispatches",
        "upload_bytes",
        "read_bytes",
        "copy_saved_pct",
        "live_graph_peak",
        "call_host_peak",
        "call_device_peak",
        "max_abs",
    ]
)
for case, err in errors(old, new).items():
    base = timings(here / "metal-fused-times.csv", case)
    for rev, metrics, counters_by_case in [
        (180, base, before),
        (181, timings(new / "mac-metal.csv", case), after),
    ]:
        ms, host, device = metrics
        dispatches, up, down, peak = counters_by_case[case]
        saved = 100 * (1 - (up + down) / sum(before[case][1:3]))
        writer.writerow(
            [
                case,
                rev,
                f"{ms:.4f}",
                f"{100 * (1 - ms / base[0]):.2f}",
                dispatches,
                up,
                down,
                f"{saved:.2f}",
                peak,
                host,
                device,
                err,
            ]
        )
