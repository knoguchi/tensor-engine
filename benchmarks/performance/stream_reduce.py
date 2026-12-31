"""Check reduction transfer accounting and replay black measurements."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def report(folder, staged=False):
    groups = defaultdict(list)
    for name in ("small" if staged else "timings", "large"):
        with (folder / (name + ".csv")).open() as f:
            for row in csv.DictReader(f):
                op = row.pop("op")
                assert float(row.pop("error")) < 1e-4
                r = {k: int(v) for k, v in row.items()}
                b, m, n, t = (r[k] for k in ("budget", "m", "n", "tiles"))
                assert 0 <= r["gpu"] <= b and r["ns"] > 0
                if r["stream"]:
                    assert t > 1 and r["gpu"] > 0
                    if staged and op == "sum":
                        assert r["h2d"] == 4*(m+2*n) and r["d2h"] == 4*n*t
                    elif staged:
                        assert 12*m*n <= r["h2d"] <= 12*m*n+8*t
                        assert r["d2h"] == 4*t
                    elif op == "sum":
                        assert r["h2d"] == 4*(m+n) and r["d2h"] == 4*n*t
                    else:
                        assert r["h2d"] == 4*m*n and r["d2h"] == 4*m*n+8*t
                elif staged and op == "sum":
                    assert t == 1 and r["h2d"] == r["d2h"] == 4*n
                else:
                    assert t == 1 and r["gpu"] == r["h2d"] == r["d2h"] == 0
                groups[op, m*n, b, r["stream"]].append(r)
    assert len(groups) == 22
    units = "bytes" if staged else "MiB"
    print(f"| Op | Elements | Budget MiB | Mode | Tiles | ms | H2D MiB | D2H {units} | GPU MiB | Host scratch {units} |")
    print("| --- | ---: | ---: | --- |" + " ---: |"*6)
    for (op, size, b, stream), samples in sorted(groups.items()):
        large = size > 2**32
        assert [r["trial"] for r in samples] == list(range(1 if large else 4))
        times = samples if large else samples[1:]
        ms = median(r["ns"] for r in times)/1e6
        (tiles, up, down, gpu, host), = {
            tuple(r[k] for k in ("tiles", "h2d", "d2h", "gpu", "host")) for r in times
        }
        d2h = f"{down:,}" if staged else f"{down/2**20:.3f}"
        scratch = f"{host:,}" if staged else f"{host/2**20:.3f}"
        print(f"| {op} | {size:,} | {b >> 20} | {'Stream' if stream else 'Whole'} | "
              f"{tiles} | {ms:.3f} | {up/2**20:.3f} | {d2h} | "
              f"{gpu/2**20:.3f} | {scratch} |")


if __name__ == "__main__":
    staged = "--stages" in sys.argv
    paths = [arg for arg in sys.argv[1:] if arg != "--stages"]
    archive = "stream-stages" if staged else "stream-reduce"
    report(Path(paths[0]) if paths else Path(__file__).parent / "history" / archive, staged)
