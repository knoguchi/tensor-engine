"""Regenerate comparison.csv from trials.csv, or import Mac, black, vostro logs."""
import csv
import statistics
import sys
from pathlib import Path

root = Path(__file__).parent
hosts = ("metal", "black", "vostro")
trials = root / "trials.csv"
keys = "device layout op rows m n".split()
if len(sys.argv) > 1:
    samples = []
    for host, path in zip(hosts, sys.argv[1:], strict=True):
        log = Path(path).read_text()
        assert "test result: ok. 1 passed" in log
        for line in log.splitlines():
            if "stride256," in line:
                samples.append([host, *line.split("stride256,")[1].split(",")])
    with trials.open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(keys + "direct_enabled round trial ns copies bytes up down peak error".split())
        out.writerows(samples)

groups = {}
with trials.open() as f:
    for row in csv.DictReader(f):
        assert float(row["error"]) == 0
        k = tuple(row[x] for x in keys)
        group = groups.setdefault(k, {"true": [], "false": []})
        group[row["direct_enabled"]].append(row)


def metrics(rows):
    assert len(rows) == 21
    assert {(int(r["round"]), int(r["trial"])) for r in rows} == {
        (i, j) for i in range(3) for j in range(7)
    }
    fixed, = {tuple(int(r[x]) for x in ("copies", "bytes", "peak", "up", "down")) for r in rows}
    return [statistics.median(int(r["ns"]) for r in rows), *fixed]


with (root / "comparison.csv").open("w") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(keys + "before_ns after_ns speedup copies_before copies_after bytes_before bytes_after peak_before peak_after up down".split())
    for host in hosts:
        ratios = []
        for k, pair in groups.items():
            if k[0] != host:
                continue
            a, b = metrics(pair["false"]), metrics(pair["true"])
            assert a[4:] == b[4:] and b[3] <= a[3]
            ratio = a[0] / b[0]
            if k[1] != "visible":
                assert a[1] > b[1] == 0
                ratios.append(ratio)
            else:
                assert a[1:] == b[1:]
            out.writerow([*k, a[0], b[0], round(ratio, 5), a[1], b[1], a[2], b[2], a[3], b[3], *a[4:]])
        assert len(ratios) == 18
        print(host, sum(r > 1 for r in ratios), statistics.median(ratios), min(ratios), max(ratios))
assert len(groups) == 63
