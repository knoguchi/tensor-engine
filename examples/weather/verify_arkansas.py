"""Read the verification frame only after the TE forecast is complete."""

import csv
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from arkansas import DX, SHAPE, XC, YC, proj, radar


def compare(path):
    rate = np.load("forecast.npy")
    y, x = np.indices((320, 448))
    xx, yy = proj(-95.595 + 0.01 * x, 35.595 - 0.01 * y)
    i = (xx - XC) / DX + (SHAPE[2] - 1) / 2
    j = (yy - YC) / DX + (SHAPE[1] - 1) / 2
    assert min(i.min(), j.min(), SHAPE[2] - 1 - i.max(), SHAPE[1] - 1 - j.max()) > 16
    init = radar(path, 30)
    maps = {
        "analysis": init[96:416, 96:544],
        "motion": init[120:440, 36:484],
        "te": map_coordinates(rate, [j, i], order=1),
        "observed": radar(path, 60)[96:416, 96:544],
    }
    np.savez_compressed("arkansas.npz", **maps)
    # Aggregate points by nearest model cell, excluding partial edge cells.
    ids = (np.rint(j).astype(int) * SHAPE[2] + np.rint(i).astype(int)).ravel()
    counts = np.bincount(ids, minlength=rate.size)
    full = counts >= 30
    coarse = {
        k: np.bincount(ids, weights=x.ravel(), minlength=rate.size)[full] / counts[full]
        for k, x in maps.items()
    }
    coarse["te"] = rate.ravel()[full]
    with open("arkansas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "grid",
                "method",
                "cells",
                "mean",
                "MAE",
                "RMSE",
                "threshold",
                "forecast",
                "observed",
                "hits",
                "CSI",
            ]
        )
        for grid, fields in [("MRMS", maps), ("6km", coarse)]:
            obs = fields["observed"].astype(float)
            print(grid, "observed mean", obs.mean())
            for name in ("analysis", "motion", "te"):
                estimate = fields[name].astype(float)
                err = estimate - obs
                stats = [
                    grid,
                    name,
                    obs.size,
                    estimate.mean(),
                    abs(err).mean(),
                    np.sqrt((err**2).mean()),
                ]
                for threshold in (1, 10, 20):
                    a, b = estimate >= threshold, obs >= threshold
                    hits = (a & b).sum()
                    w.writerow(
                        stats
                        + [threshold, a.sum(), b.sum(), hits, hits / (a | b).sum()]
                    )


if __name__ == "__main__":
    compare(sys.argv[1])
