"""Trace warm-bubble stability on TE and an independent Float64 solver."""

import argparse
import csv
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from dynamics import BASE, STATE, stage
from graph import Field, Runner
from kessler import physics
from numpy_weather import rain_step, rk, widen

DT = 0.5
SAVE = (0, 1200, 2400, 3000, 3100, 3150, 3200, 3214)
FIELDS = STATE + ["pi", "total"]
STAGES = ["rk1", "rk2", "rk3", "rain"]


class Solver:
    def __init__(self, stack, a, backend, donor):
        self.donor = donor
        self.ref = backend == "numpy64"
        self.resident = backend == "metal"
        self.state = widen(a) if self.ref else a.copy()
        if self.ref:
            return
        constants = (
            ("background", "basegas", "basepi", "basep", "top", "bottom")
            if self.resident
            else ()
        )
        graphs = [
            stage(DT / j, 1000, 500, horizontal_self_upwind=donor) for j in (3, 2, 1)
        ]
        self.plans = []
        for g in graphs + [physics(DT, 500)]:
            plan = Runner(g, a, backend in ("metal", "cuda"), constants=constants)
            stack.callback(plan.close)
            self.plans.append(plan)
        if self.resident:
            for k in STATE + ["total"]:
                self.state[k] = Field.create(self.plans[0], a[k])

    def advance(self):
        a = self.state
        base = a.copy()
        a.update({old: base[k] for old, k in zip(BASE, STATE)})
        for j, name in enumerate(STAGES):
            if self.ref:
                new = (
                    rk(a, base, DT / (3 - j), donor=self.donor)
                    if j < 3
                    else rain_step(a, DT)
                )
            else:
                plan = self.plans[j]
                new = plan.resident(a) if self.resident else plan(a)
            a.update(new)
            yield (
                name,
                {k: (v.read() if isinstance(v, Field) else v) for k, v in new.items()},
            )


def peak(a):
    k = max(("u", "v", "w"), key=lambda k: np.abs(a[k]).max())
    p = np.unravel_index(np.abs(a[k]).argmax(), a[k].shape)
    return k, p


def trajectory(a, backend, writer, folder, *, start=0, donor=False, save=False):
    run = "initial" if not start else ("donor" if donor else "restart")
    state = widen(a) if backend == "numpy64" else a.copy()
    seen = set()
    with (
        ExitStack() as stack,
        np.errstate(invalid="ignore", over="ignore", divide="ignore"),
    ):
        solver = Solver(stack, a, backend, donor)
        for t in range(start + 1, 3601):
            for name, new in solver.advance():
                state.update(new)

                def log(event, k, p, x, y=None, z=None, *, t=t, name=name):
                    writer.writerow([backend, run, t, name, event, k, *p, x, y, z])

                if name != "rain":
                    for k in ("u", "v", "w"):
                        for bound in (40, 100, 300):
                            if (k, bound) not in seen and np.abs(new[k]).max() >= bound:
                                seen.add((k, bound))
                                p = np.unravel_index(
                                    np.abs(new[k]).argmax(), new[k].shape
                                )
                                log(f"speed_{bound}", k, p, new[k][p])
                for k in ("rho", "theta", "pi"):
                    if k in new and new[k].min() <= 0 and k not in seen:
                        seen.add(k)
                        p = np.unravel_index(new[k].argmin(), new[k].shape)
                        log("nonpositive", k, p, new[k][p])
                bad = [k for k, v in new.items() if not np.isfinite(v).all()]
                if bad and "nonfinite" not in seen:
                    seen.add("nonfinite")
                    for k in bad:
                        p = tuple(np.argwhere(~np.isfinite(new[k]))[0])
                        gas = (
                            state["rho"][p]
                            * state["theta"][p]
                            * (1 + state["vapor"][p] * (461.6 / 287))
                            / state["basegas"][p]
                        )
                        log("nonfinite", k, p, gas, state["rho"][p], state["theta"][p])
                if name == "rain" and not new["courant"].max() < 0.75:
                    p = np.unravel_index(new["courant"].argmax(), new["courant"].shape)
                    log("stop", "courant", p, new["courant"][p])
                    return
            if "nonfinite" in seen:
                return
            if t in SAVE or t == 3600:
                k, p = peak(state)
                log("peak", k, p, state[k][p])
                if save and t in SAVE:
                    np.savez(folder / f"step-{t}.npz", **{k: state[k] for k in FIELDS})
                terms = {}
                pred = rk(widen(state), widen(state), DT, terms=terms)
                for k in ("u", "v"):
                    p = (6, 7, 7)
                    left, right, c, d = terms[k]
                    log("neighbors", k, p, left[p], state[k][p], right[p])
                    log("accel", k, p, c[p], d[p], (pred[k][p] - state[k][p]) / DT)


def load(folder, t):
    with np.load(folder / "initial.npz") as data:
        a = dict(data)
    if t:
        with np.load(folder / f"step-{t}.npz") as data:
            a.update(data)
    return a


def local_errors(folder, backend, writer):
    # Reset to identical inputs for every stage, including the RK base.
    for t in SAVE:
        a = load(folder, t)
        with ExitStack() as stack, np.errstate(invalid="ignore"):
            te = Solver(stack, a, backend, False)
            base = widen(a)
            current = base.copy()
            for j, (name, new) in enumerate(te.advance()):
                ref = (
                    rk(current, base, DT / (3 - j)) if j < 3 else rain_step(current, DT)
                )
                for k, x in new.items():
                    y = ref[k]
                    finite = np.isfinite(x) & np.isfinite(y)
                    err = np.abs(x[finite] - y[finite])
                    writer.writerow(
                        [
                            backend,
                            t + 1,
                            name,
                            k,
                            err.max(),
                            np.count_nonzero(~np.isfinite(x)),
                            np.count_nonzero(~np.isfinite(y)),
                            np.count_nonzero(np.isfinite(x) != np.isfinite(y)),
                        ]
                    )
                current.update(widen(new))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("backend", choices=("cpu", "numpy64", "metal", "cuda"))
    parser.add_argument(
        "--save", action="store_true", help="save common CPU inputs on the first host"
    )
    args = parser.parse_args()
    folder = args.folder
    backend = args.backend
    label = ("mac" if sys.platform == "darwin" else "black") + "-" + backend
    if args.save and backend != "cpu":
        parser.error("only save CPU inputs")
    with (folder / f"{label}-events.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "backend",
                "run",
                "step",
                "stage",
                "event",
                "variable",
                "z",
                "y",
                "x",
                "value",
                "aux1",
                "aux2",
            ]
        )
        trajectory(load(folder, 0), backend, w, folder, save=args.save)
        f.flush()
        for donor in [False, True]:
            trajectory(load(folder, 3000), backend, w, folder, start=3000, donor=donor)
    if backend != "numpy64":
        with (folder / f"{label}-errors.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "backend",
                    "step",
                    "stage",
                    "field",
                    "max_abs",
                    "te_invalid",
                    "ref_invalid",
                    "mask_difference",
                ]
            )
            local_errors(folder, backend, w)


if __name__ == "__main__":
    main()
