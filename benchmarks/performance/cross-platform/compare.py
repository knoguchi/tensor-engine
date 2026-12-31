"""Compare every Float32 output pair from two cross_platform runs."""

import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

mac, linux = map(Path, sys.argv[1:])
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["case", "outputs", "left", "right", "different", "max_abs"])
for case in ["dense64", "dense512", "d2q9", "dynamics", "rain"]:
    results = {}
    for backend, root, device in [
        ("mac-cpu", mac, 0),
        ("metal", mac, 1),
        ("linux-cpu", linux, 0),
        ("cuda", linux, 1),
    ]:
        data = np.fromfile(root / f"{case}.{device}", dtype="<f4")
        if not data.size or not np.isfinite(data).all():
            raise ValueError((case, backend))
        results[backend] = data
    for left, right in combinations(results, 2):
        a, b = results[left], results[right]
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-5, equal_nan=False)
        writer.writerow(
            [
                case,
                a.size,
                left,
                right,
                np.count_nonzero(a != b),
                float(abs(a - b).max()),
            ]
        )
