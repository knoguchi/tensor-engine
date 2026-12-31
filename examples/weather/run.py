"""One TE call per RK stage, then one for Kessler physics."""

import argparse
import sys
import time
from collections.abc import Mapping

import numpy as np
from dynamics import BASE, STATE, initial, stage
from graph import Field, Runner
from kessler import physics


def inventory(a, dz):
    water = a["rho"] * (a["vapor"] + a["cloud"] + a["rain"])
    return np.array(
        [a["rho"].sum(dtype="d"), dz * water.sum(dtype="d") + a["total"].sum(dtype="d")]
    )


class Snapshot(Mapping):
    """Read back only fields requested by an observer or a stability check."""

    def __init__(self, values):
        self.values_by_name = values

    def __getitem__(self, name):
        value = self.values_by_name[name]
        return value.read() if isinstance(value, Field) else value

    def __iter__(self):
        return iter(self.values_by_name)

    def __len__(self):
        return len(self.values_by_name)


def simulate(
    a,
    steps,
    dt,
    dx,
    dz,
    gpu=False,
    *,
    observe=None,
    metrics=None,
    resident=None,
    overlap=True,
):
    if resident is None:
        resident = gpu and sys.platform == "darwin"
    if resident and not gpu:
        raise ValueError("resident execution requires a GPU")
    constants = (
        ("background", "basegas", "basepi", "basep", "top", "bottom")
        if resident
        else ()
    )
    start = time.perf_counter()
    plans = []
    try:
        for i in (3, 2, 1):
            plans.append(Runner(stage(dt / i, dx, dz), a, gpu, constants=constants))
        micro = Runner(physics(dt, dz), a, gpu, constants=constants)
    except Exception:
        for plan in plans:
            plan.close()
        raise
    init = time.perf_counter() - start
    before = inventory(a, dz)
    start = time.perf_counter()
    try:
        values = a
        if resident:
            values = dict(a)
            for k in STATE + ["total"]:
                values[k] = Field.create(plans[0], a[k])
        view = Snapshot(values) if resident else a
        ahead = None
        for step in range(steps):
            values.update({old: values[k] for old, k in zip(BASE, STATE)})
            if ahead is not None:
                values.update(ahead)
            else:
                values.update(
                    plans[0].resident(values) if resident else plans[0](values)
                )
            ahead = None
            for plan in (*plans[1:], micro):
                values.update(plan.resident(values) if resident else plan(values))
            if resident and overlap and step + 1 < steps:
                # RK1 reads the new state but never the Courant diagnostic.
                # Keep its outputs private until all current-step checks pass.
                next_inputs = values.copy()
                next_inputs.update({old: values[k] for old, k in zip(BASE, STATE)})
                ahead = plans[0].resident(next_inputs, read=values["courant"])
                del next_inputs
            if not view["courant"].max() < 0.75:
                raise ValueError("sedimentation needs substeps; reduce dt")
            if observe is not None:
                observe(step + 1, view)
            if (step + 1) % 100 == 0 or step == steps - 1:
                if not all(np.isfinite(view[k]).all() for k in STATE + ["pi", "total"]):
                    raise ValueError("nonfinite state")
                if (
                    view["rho"].min() <= 0
                    or min(view[k].min() for k in ["rain", "vapor", "cloud"]) < 0
                ):
                    raise ValueError("invalid density or water")
                print(
                    f"t={(step + 1) * dt:g}s max w={view['w'].max():.4f} m/s "
                    f"cloud={view['cloud'].max() * 1000:.4f} g/kg rain={view['total'].max():.7g} mm",
                    flush=True,
                )
        if resident:
            a.update(view)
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
