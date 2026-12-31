"""One TE call per RK stage, then one for Kessler physics."""

import argparse
import time

import numpy as np
from dynamics import BASE, STATE, initial, stage
from graph import Runner
from kessler import physics


def inventory(a, dz):
    water = a["rho"] * (a["vapor"] + a["cloud"] + a["rain"])
    return np.array(
        [a["rho"].sum(dtype="d"), dz * water.sum(dtype="d") + a["total"].sum(dtype="d")]
    )


def simulate(a, steps, dt, dx, dz, gpu=False, *, observe=None, metrics=None):
    start = time.perf_counter()
    plans = []
    try:
        for i in (3, 2, 1):
            plans.append(Runner(stage(dt / i, dx, dz), a, gpu))
        micro = Runner(physics(dt, dz), a, gpu)
    except Exception:
        for plan in plans:
            plan.close()
        raise
    init = time.perf_counter() - start
    before = inventory(a, dz)
    start = time.perf_counter()
    try:
        for step in range(steps):
            a.update({old: a[k] for old, k in zip(BASE, STATE)})
            for plan in plans:
                a.update(plan(a))
            a.update(micro(a))
            if not a["courant"].max() < 0.75:
                raise ValueError("sedimentation needs substeps; reduce dt")
            if observe is not None:
                observe(step + 1, a)
            if (step + 1) % 100 == 0 or step == steps - 1:
                if not all(np.isfinite(a[k]).all() for k in STATE + ["pi", "total"]):
                    raise ValueError("nonfinite state")
                if (
                    a["rho"].min() <= 0
                    or min(a[k].min() for k in ["rain", "vapor", "cloud"]) < 0
                ):
                    raise ValueError("invalid density or water")
                print(
                    f"t={(step + 1) * dt:g}s max w={a['w'].max():.4f} m/s "
                    f"cloud={a['cloud'].max() * 1000:.4f} g/kg rain={a['total'].max():.7g} mm",
                    flush=True,
                )
        elapsed = time.perf_counter() - start
        peak = np.max([list(r.peak) for r in plans + [micro]], axis=0)
        if metrics is not None:
            metrics.append((elapsed, *peak))
        drift = inventory(a, dz) / before - 1
        print(
            f"init={init:.4f}s run={elapsed:.4f}s peak host/device={peak} mass/water drift={drift}"
        )
        if np.max(abs(drift)) > 1e-4:
            raise ValueError("conservation failure")
    finally:
        for r in plans + [micro]:
            r.close()
    return {k: a[k] for k in STATE + ["pi", "total"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--shape", type=int, nargs=3, default=(16, 32, 32), metavar=("Z", "Y", "X")
    )
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--save")
    args = p.parse_args()
    if min(args.shape) < 3 or args.steps < 1 or args.shape[0] > 24:
        p.error("use 3–24 layers, at least 3 rows and columns, and positive steps")
    result = simulate(
        initial(tuple(args.shape), 1000, 500), args.steps, 0.5, 1000, 500, args.gpu
    )
    if args.save:
        np.savez(args.save, **result)
