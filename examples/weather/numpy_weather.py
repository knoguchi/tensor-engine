"""Float64 control for the 16³ warm bubble, independent of TE and its graph.

Use native NumPy powers and division. The input is the actual rounded
Float32 initial state or a saved TE checkpoint widened to Float64.
"""

import numpy as np
from dynamics import STATE


def widen(a):
    return {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in a.items()}


def rk(a, base, dt, *, donor=False, terms=None):
    """Recompute the finite differences on 1 km horizontal and 500 m vertical cells."""
    rho, _theta, vapor, cloud, rain, *vel = (a[k] for k in STATE)
    spacing = (1000.0, 1000.0, 500.0)
    offsets = [("west", "east"), ("south", "north"), ("below", "above")]

    def neighbor(x, d, sign):
        shifted = x.ravel()[a[offsets[d][sign]]]
        if d == 2 and not sign:
            shifted[0] = 0
        return shifted

    def face(x, d):
        return (x + neighbor(x, d, 1)) / 2

    def div(flux):
        return sum((x - neighbor(x, d, 0)) / spacing[d] for d, x in enumerate(flux))

    mass = [s * face(rho, d) for d, s in enumerate(vel)]
    new = {"rho": base["rho"] - dt * div(mass)}
    for name in ("theta", "vapor", "cloud", "rain"):
        q = a[name]
        flux = [
            f
            * (
                face(q, d)
                if name == "theta"
                else np.where(f >= 0, q, neighbor(q, d, 1))
            )
            for d, f in enumerate(mass)
        ]
        value = (base["rho"] * base[name] - dt * div(flux)) / new["rho"]
        new[name] = value if name == "theta" else np.maximum(value, 0)

    def gas(state):
        return (
            state["rho"]
            * state["theta"]
            * (1 + state["vapor"] * (461.6 / 287))
            / a["basegas"]
        )

    pressure = a["basep"] * (gas(a) ** (1004 / 717) - 1)
    density = rho * (1 + vapor + cloud + rain)
    center = [(x + neighbor(x, d, 0)) / 2 for d, x in enumerate(vel)]
    for axis, name in enumerate(("u", "v", "w")):
        x = vel[axis]
        force = (pressure - neighbor(pressure, axis, 1)) / spacing[axis]
        if axis == 2:
            force -= 9.81 * face(density - a["background"], 2)
        accel = force / face(density, axis)
        for d, h in enumerate(spacing):
            adv = x if axis == d else face(center[d], axis)
            left, right = neighbor(x, d, 0), neighbor(x, d, 1)
            centered = -adv * (right - left) / (2 * h)
            if axis == d and d < 2:
                upwind = -adv * np.where(adv >= 0, x - left, right - x) / h
                if terms is not None:
                    terms[name] = (left, right, centered, upwind)
                if donor:
                    centered = upwind
            accel += centered
        new[name] = base[name] + dt * accel
    new["w"][-1] = 0
    new["pi"] = a["basepi"] * gas(new) ** (287 / 717)
    return new


def rain_step(a, dt):
    t, v, c, r, rho, pi = (
        a[k] for k in ("theta", "vapor", "cloud", "rain", "rho", "pi")
    )
    rcgs = rho / 1000
    vt = 36.34 * np.maximum(r * rcgs, 0) ** 0.1364 * np.sqrt(rho[0] / rho)
    flux = rho * r * vt
    incoming = np.zeros_like(flux)
    incoming[:-1] = flux[1:]
    fallen = r + dt * (incoming - flux) / (500 * rho)
    total = a["total"].copy()
    total[0] += dt * flux[0]
    factor = 1 / (1 + 2.2 * dt * np.maximum(r, 0) ** 0.875)
    produced = c * (1 - factor) + factor * 0.001 * dt * np.maximum(c - 0.001, 0)
    c = np.maximum(c - produced, 0)
    r = np.maximum(fallen + produced, 0)
    temp = pi * t
    p = 1e5 * pi ** (1004 / 287)
    delta = temp - 29.65
    es = 611.2 * np.exp(17.67 * (temp - 273.15) / delta)
    qs = 287 / 461.6 * es / (p - es)
    prod = (v - qs) / (
        1 + p / (p - es) * qs * 17.67 * (273.15 - 29.65) * 2.5e6 / 1004 / delta**2
    )
    water = rcgs * r
    evap = dt * (1.6 + 124.9 * water**0.2046) * water**0.525 * np.maximum(qs - v, 0)
    evap /= (2.55e8 / (p * qs) + 5.4e5) * rcgs * qs
    evap = np.minimum(np.minimum(evap, np.maximum(-prod - c, 0)), r)
    cond = np.maximum(prod, -c)
    return {
        "theta": t + 2.5e6 / (1004 * pi) * (cond - evap),
        "vapor": np.maximum(v - cond + evap, 0),
        "cloud": c + cond,
        "rain": r - evap,
        "total": total,
        "courant": vt * dt / 500,
    }
