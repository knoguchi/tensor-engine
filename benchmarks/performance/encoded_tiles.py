"""Check matched #152 and streamed products, then report milliseconds and MiB."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

MIB = 1 << 20


def report(path):
    samples = defaultdict(dict)
    with path.open() as data:
        for raw in csv.DictReader(data):
            mode, fmt = raw.pop("mode"), raw.pop("format")
            assert mode in ("baseline", "stream") and fmt in ("Q8_0", "Int8")
            assert float(raw.pop("max_abs")) == 0
            row = {k: int(v) for k, v in raw.items()}
            m, k, n, budget = (row[x] for x in ("m", "k", "n", "budget"))
            key = fmt, m, k, n, budget
            weight = k * n if fmt == "Int8" else k // 32 * n * 34
            assert weight == row["weight_bytes"] and row["ns"] > 0
            if mode == "baseline" and budget < weight:
                assert row["h2d"] == row["d2h"] == row["peak_device"] == 0
            else:
                assert row["h2d"] >= weight + 4 * m * k
                assert row["d2h"] == 4 * m * n
                assert 0 < row["peak_device"] <= budget
            pair = mode, row["trial"]
            assert pair not in samples[key]
            samples[key][pair] = row

    assert len(samples) == 26
    print("| Storage | M × K × N | Budget | #152 ms | Stream ms | Change | H2D | D2H | GPU peak |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for (fmt, m, k, n, budget), runs in samples.items():
        modes = ("baseline", "stream")
        trials = range(1, 4 if k * n > 16 << 30 else 8)
        assert set(runs) == {(mode, t) for mode in modes for t in trials}
        old, new = (median(runs[mode, t]["ns"] for t in trials) / 1e6 for mode in modes)

        def comparison(field):
            a, b = (max(runs[mode, t][field] for t in trials) for mode in modes)
            return f"{a/MIB:.3f} → {b/MIB:.3f}" if a != b else f"{a/MIB:.3f}"

        print(f"| {fmt} | {m} × {k} × {n} | {budget//MIB} | {old:.3f} | {new:.3f} | "
              f"{100*(new/old-1):+.2f}% | {comparison('h2d')} | {comparison('d2h')} | "
              f"{comparison('peak_device')} |")


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else
           Path(__file__).parent / "history/encoded-tiles/black.csv")
