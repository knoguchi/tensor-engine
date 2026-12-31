"""UIUC B737B coordinates in chord units, nose to the left."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from matplotlib.path import Path as Polygon
from scipy.interpolate import PchipInterpolator

from case import run

URL = "https://m-selig.ae.illinois.edu/ads/coord/b737b.dat"


def outline(angle, chord, x0, y0):
    path = Path("b737b.dat")
    if not path.exists():
        with urlopen(URL, timeout=30) as response:
            path.write_bytes(response.read())
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "851e292dcb775b3041e32abe25b69b3a75a07c0644520d03386d1114801543ec"
    ):
        raise ValueError("unexpected B737B coordinates")
    upper, lower = np.loadtxt(path, skiprows=2).reshape(2, 23, 2)
    t = np.linspace(0, 1, 501)
    points = np.concatenate(
        [
            np.column_stack((x, PchipInterpolator(*side.T)(x)))
            for x, side in [(t, upper), (t[::-1], lower)]
        ]
    )
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    return (points - [0.25, 0]) @ np.array([[c, -s], [s, c]]) * chord + [x0, y0]


def wing(angle, chord=96, shape=(384, 768)):
    h, w = shape
    points = outline(angle, chord, w * 0.3125, h * 0.5)
    y, x = np.indices(shape)
    return (
        Polygon(points)
        .contains_points(np.column_stack((x.ravel(), y.ravel())))
        .reshape(shape)
    )


if __name__ == "__main__":
    for angle in [0, 10, 20]:
        run(f"wing{angle}", wing(angle), 0.07, 800, 96, 32000, 50, (192, 400))
