"""Convert a #81 calibration into placement benchmark input."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

HISTORY = Path(__file__).resolve().parent / "history"


def calibration(source=HISTORY/"costs-pr81/costs.json"):
    table = json.loads(source.read_text())
    if table["schema"] != 1 or table["metadata"]["dtype"] != "Float32":
        raise ValueError("unsupported calibration")
    copies = defaultdict(list)
    for row in table["costs"]:
        wall = row["wall_ns"]
        yield row["op"], row["rows"], row["k"], row["n"], wall["cpu"]["p50"], wall["resident"]["p50"]
        for name, size, direction in (("x_upload", "x_bytes", "upload"),
                                       ("rhs_upload", "rhs_bytes", "upload"),
                                       ("download", "out_bytes", "download")):
            if row[size]:
                copies[direction, row[size]].append(wall[name]["p50"])
    for key, values in sorted(copies.items()):
        yield *key, round(median(values))


if __name__ == "__main__":
    for line in calibration():
        print(*line)
