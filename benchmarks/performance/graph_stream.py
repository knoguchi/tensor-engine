"""Replay end-to-end graph streaming results, including CPU fallback."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def report(folder):
    groups = defaultdict(list)
    for name in ("small", "base", "wide"):
        with (folder / (name + ".csv")).open() as f:
            for row in csv.DictReader(f):
                r = {k: int(v) for k, v in row.items() if k != "case"}
                key = (row["case"], r["rows"], r["m"], r["n"], r["budget"], r["mode"])
                assert 0 <= r["device_peak"] <= r["budget"] and r["ns"] > 0
                if r["mode"]:
                    assert r["h2d"] == 4*(r["m"]*r["rows"] + r["n"])
                    assert r["d2h"] == 4*r["m"]*r["rows"]*(1 + (row["case"] == "fork"))
                    assert r["host_peak"] == 0
                groups[key].append(r)
    assert len(groups) == 15
    print("| Graph | Rows | M | N | Budget MiB | Mode | Tiles | ms | H2D KiB | D2H KiB | GPU MiB | Host MiB |")
    print("| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (kind, rows, m, n, budget, mode), samples in sorted(groups.items()):
        once = m == 262145 and not mode
        assert [r["trial"] for r in samples] == list(range(1 if once else 4))
        timed = samples if once else samples[1:]
        ms = median(r["ns"] for r in timed)/1e6
        metrics = ("tiles", "h2d", "d2h", "device_peak", "host_peak")
        (tiles, up, down, gpu, host), = {tuple(r[k] for k in metrics) for r in timed}
        print(f"| {kind} | {rows} | {m} | {n} | {budget >> 20} | "
              f"{'Stream' if mode else 'Whole'} | {tiles} | {ms:.2f} | {up/1024:.2f} | "
              f"{down/1024:.2f} | {gpu/2**20:.3f} | {host/2**20:.3f} |")


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "history/graph-stream")
