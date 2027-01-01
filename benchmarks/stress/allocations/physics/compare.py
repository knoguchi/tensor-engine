"""Check field snapshots across builds and join independent diagnostics."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "replay/physics"))
import report


def rows(path):
    with path.open() as f:
        return {(r["case"], int(r["steps"])): r for r in csv.DictReader(f)}


def main(before, after):
    report.modes = tuple(
        Path(d).resolve(strict=True) / "direct" for d in [before, after]
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "steps",
            "revision",
            "trials",
            "median_ms",
            "peak_host_bytes",
            "peak_device_bytes",
            "checked",
            "max_abs_error",
            "allocations",
            "syncs",
            "syncs_before_last_alloc",
            "process_peak_bytes",
            "samples",
        ]
    )
    for suite, wind, weather in [("simulations", 256, 1200), ("long", 4096, 2400)]:
        for (
            case,
            n,
            mode,
            trials,
            ms,
            host,
            device,
            captures,
            replays,
            invalidations,
            checked,
            error,
        ) in report.results(suite, wind, weather):
            if captures or replays or invalidations:
                raise ValueError("expected direct submission")
            stats = rows(mode.parent / "allocations.csv")[case, n]
            peak = rows(mode.parent / "peak.csv")[case, n]
            if stats["mode"] != "direct" or peak["mode"] != "direct":
                raise ValueError("unexpected policy")
            writer.writerow(
                [
                    case,
                    n,
                    "before" if mode == report.modes[0] else "after",
                    trials,
                    ms,
                    host,
                    device,
                    checked,
                    error,
                    stats["allocations"],
                    stats["syncs"],
                    stats["syncs_before_last_alloc"],
                    peak["process_peak_bytes"],
                    peak["samples"],
                ]
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
