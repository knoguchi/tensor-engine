"""One-hour hindcast, using only the 01 UTC analysis and initial radar field."""

import argparse
from pathlib import Path

import eccodes as ec
import numpy as np
from pyproj import Proj
from scipy.ndimage import gaussian_filter, map_coordinates

from dynamics import BASE, CP, EPS, RD, STATE, G, initial, stage
from graph import Graph, Runner
from hrrr import LEVELS, VAR
from kessler import physics

DX, DZ, DT = 6000, 1000, 1.5
SHAPE = (10, 128, 144)
proj = Proj(proj="lcc", lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229)
X0, Y0 = proj(-122.719528, 21.138123)
XC, YC = proj(-93.36, 34)
RADAR = np.dtype([("t", "<u4"), ("rate", "<f4", (512, 640))])


def radar(path, t):
    with open(path, "rb") as f:
        f.seek(t * RADAR.itemsize)
        row = np.fromfile(f, RADAR, 1)[0]
    if row["t"] != t or not np.all((row["rate"] >= 0) & np.isfinite(row["rate"])):
        raise ValueError("invalid MRMS input")
    return row["rate"]


def xy():
    y, x = np.indices(SHAPE[1:])
    return XC + (x - (SHAPE[2] - 1) / 2) * DX, YC + (y - (SHAPE[1] - 1) / 2) * DX


def grib(name, h):
    with open(f"analysis/{name}{h}.grb", "rb") as f:
        g = ec.codes_grib_new_from_file(f)
        try:
            for key, value in {
                "dataDate": 20250501,
                "dataTime": 100,
                "step": 0,
                "level": h,
                "Nx": 1799,
                "Ny": 1059,
                "scanningMode": 64,
                "numberOfMissing": 0,
            }.items():
                if ec.codes_get(g, key) != value:
                    raise ValueError((name, h, key))
            return ec.codes_get_values(g).reshape(1059, 1799)
        finally:
            ec.codes_release(g)


def analysis():
    x, y = xy()
    coords = [(y - Y0) / 3000, (x - X0) / 3000]

    def sample(name, h):
        return map_coordinates(
            gaussian_filter(grib(name, h), 0.85), coords, order=1, mode="nearest"
        )

    levels = {k: np.stack([sample(k, h) for h in LEVELS]) for k in VAR}
    height = levels.pop("HGT")
    if not (np.diff(height, axis=0) > 0).all():
        raise ValueError("nonmonotonic pressure levels")
    z = np.arange(SHAPE[0])[:, None, None] * DZ + DZ / 2
    lower = np.sum(height[:, None] < z, axis=0) - 1
    if lower.min() < 0 or lower.max() >= len(LEVELS) - 1:
        raise ValueError("need more vertical levels")

    def at(a, d):
        return np.take_along_axis(a, lower + d, axis=0)

    weight = (z - at(height, 0)) / (at(height, 1) - at(height, 0))

    def interp(a):
        return (1 - weight) * at(a, 0) + weight * at(a, 1)

    p = np.exp(
        interp(
            np.broadcast_to(np.log(np.array(LEVELS)[:, None, None] * 100), height.shape)
        )
    )
    out = {k: interp(a) for k, a in levels.items()}
    np.savez("hrrr.npz", p=p, **out)


def prepare(path):
    if not Path("hrrr.npz").exists():
        analysis()
    raw = np.load("hrrr.npz")
    p, t, q = raw["p"], raw["TMP"], raw["SPFH"]
    vapor = q / (1 - q)
    rho = p / (RD * t * (1 + vapor / EPS))
    pi = (p / 1e5) ** (RD / CP)
    avg = lambda a: a.mean(axis=(1, 2), keepdims=True)
    basep = avg(p)
    basepi = (basep / 1e5) ** (RD / CP)
    a = initial(SHAPE, DX, DZ, False)

    def face(s, d):
        return 0.5 * (s + np.roll(s, -1, axis=d))

    w = face(-raw["VVEL"] * (1 - q) / (G * rho), 0)
    w[-1] = 0
    rain = raw["RWMR"].copy()
    # MRMS is north-first. Invert the Kessler surface mass flux at z=500 m.
    lon, lat = proj(*xy(), inverse=True)
    radar0 = gaussian_filter(radar(path, 30), (2.1, 2.6))
    rate = map_coordinates(
        radar0,
        [(36.555 - lat) * 100, (lon + 96.555) * 100],
        order=1,
        mode="constant",
        cval=-1,
    )
    use = rate >= 0
    qr = (np.maximum(rate, 0) / (3600 * 36.34 * 0.001**0.1364)) ** (1 / 1.1364) / rho[0]
    rain[0, use] = qr[use]
    a.update(
        rho=rho,
        theta=t / pi,
        pi=pi,
        vapor=vapor,
        cloud=raw["CLMR"],
        rain=rain,
        u=face(raw["UGRD"], 2),
        v=face(raw["VGRD"], 1),
        w=w,
        basep=basep,
        basepi=basepi,
        basegas=basep / (RD * basepi),
        background=avg(rho * (1 + vapor)),
    )
    for k, v in a.items():
        if v.dtype != np.uint32:
            a[k] = np.broadcast_to(v, SHAPE).astype("f", order="C", copy=True)
        if not np.isfinite(a[k]).all():
            raise ValueError(k)
    return a


def boundary():
    # Fixed outer cells plus an inward relaxation zone. Reference fields are
    # frozen at 01 UTC. Apply a constant-latitude Coriolis rotation in the interior.
    g = Graph(" ".join(STATE + BASE) + " relax", "above")
    *args, r, _ = g.inputs()
    current = args[:8]
    u, v = current[-3:-1]
    fdt = 2 * 7.292115e-5 * np.sin(np.deg2rad(34)) * DT
    current[-3] = u + float(fdt) * v
    current[-2] = v - float(fdt) * u
    return g.finish({k: x + r * (b - x) for k, x, b in zip(STATE, current, args[8:])})


def forecast(path, gpu=True):
    a = prepare(path)
    y, x = np.indices(SHAPE[1:])
    edge = np.minimum.reduce([x, y, SHAPE[2] - 1 - x, SHAPE[1] - 1 - y])
    r = np.where(edge < 2, 1, np.maximum(1 - edge / 16, 0) ** 2 * DT / 30)
    a["relax"] = np.broadcast_to(r, SHAPE).astype("f", order="C", copy=True)
    fixed = {old: a[k] for old, k in zip(BASE, STATE)}
    plans = [Runner(stage(DT / i, DX, DZ, upwind=True), a, gpu) for i in (3, 2, 1)]
    micro = Runner(physics(DT, DZ), a, gpu)
    relax = Runner(boundary(), a, gpu)
    import time

    start = time.perf_counter()
    try:
        for i in range(1, round(3600 / DT) + 1):
            a.update({old: a[k] for old, k in zip(BASE, STATE)})
            for plan in plans:
                a.update(plan(a))
            a.update(micro(a))
            if not a["courant"].max() < 0.75:
                raise ValueError("invalid sedimentation")
            a.update(fixed)
            a.update(relax(a))
            if i % 100 == 0:
                print(
                    i * DT,
                    "s",
                    time.perf_counter() - start,
                    "wall sec",
                    *[float(abs(a[k]).max()) for k in ("u", "v", "w", "total")],
                    flush=True,
                )
                if a["rho"].min() <= 0 or not all(
                    np.isfinite(a[k]).all() for k in STATE + ["total"]
                ):
                    raise ValueError("unstable")
        # Evaluate instantaneous surface flux, not the previous hour's total.
        a["total"] = np.zeros(SHAPE, "f")
        rate = micro(a)["total"][0] * (3600 / DT)
        if not np.all(np.isfinite(rate) & (rate >= 0)):
            raise ValueError("bad rate")
        np.save("forecast.npy", rate)
    finally:
        for run in plans + [micro, relax]:
            run.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("radar_path")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    forecast(args.radar_path, not args.cpu)
