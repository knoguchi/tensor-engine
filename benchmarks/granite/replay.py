"""Check the Granite mixed replay sweep and print warm median throughput."""
import csv
from pathlib import Path
from statistics import median
import sys


def report(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 90
    for prompt in (128, 512, 1024, 2048, 4096):
        table = []
        for mode in ("direct", "existing", "replay"):
            rows = [r for r in data if int(r["prompt"]) == prompt and r["mode"] == mode]
            assert [int(r["trial"]) for r in rows] == list(range(6))
            for i, row in enumerate(rows, 1):
                assert int(row["mismatches"]) == 0
                expected = {"direct": (0, 0), "existing": (i, 128 * i), "replay": (2, 129 * i)}
                assert (int(row["captures"]), int(row["launches"])) == expected[mode]
            setup, = {int(r["prepare_ns"]) for r in rows}
            peak = max(int(r["peak_bytes"]) for r in rows)
            pp = prompt * 1e9 / median(int(r["prefill_ns"]) for r in rows[1:])
            tg = 128e9 / median(int(r["decode_ns"]) for r in rows[1:])
            table.append((pp, tg, peak))
            print(f"| {prompt} | {mode} | {setup / 1e6:.3f} | {pp:.1f} | {tg:.2f} | {peak/2**20:.2f} |")
        assert table[0][2] == table[2][2]


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else
           Path(__file__).parent / "history/replay/black.csv")
