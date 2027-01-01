"""Idealized Cartesian compressible moist dynamics on an Arakawa C grid."""

import numpy as np

from graph import Graph

G, RD, CP, EPS = 9.81, 287.0, 1004.0, 287 / 461.6
STATE = ["rho", "theta", "vapor", "cloud", "rain", "u", "v", "w"]
BASE = ["old_" + k for k in STATE]


def initial(shape, dx, dz, bubble=True):
    nz, ny, nx = shape
    idx = np.arange(nx * ny * nz, dtype=np.uint32).reshape(shape)
    k, j, i = np.indices(shape)
    a = {"ground": idx % (nx * ny), "bottom": (k == 0), "top": (k == nz - 1)}
    for axis, left, right in [
        (2, "west", "east"),
        (1, "south", "north"),
        (0, "below", "above"),
    ]:
        a[left] = np.roll(idx, 1, axis)
        a[right] = np.roll(idx, -1, axis)
    a["below"][0] = idx[0]
    a["above"][-1] = idx[-1]

    # Integrate a hydrostatic profile from the ground using virtual temperature.
    z = dz * (k + 0.5)
    temp = 300 - 0.0065 * z
    vapor = 0.016 * np.exp(-z / 2100)
    tv = temp * (1 + vapor / EPS) / (1 + vapor)
    jump = G * dz / (RD * tv)
    pressure = 1e5 * np.exp(-np.cumsum(jump, axis=0) + 0.5 * jump)
    pi = (pressure / 1e5) ** (RD / CP)
    theta = temp / pi
    radius = np.sqrt(
        ((i - nx // 2) * dx / 4000) ** 2
        + ((j - ny // 2) * dx / 4000) ** 2
        + ((z - 1600) / 1500) ** 2
    )
    anomaly = (
        np.cos(np.minimum(radius, 1) * np.pi / 2) ** 2 if bubble else np.zeros(shape)
    )
    base = pressure / (RD * temp * (1 + vapor / EPS))
    a["background"] = base * (1 + vapor)
    a["basegas"] = base * theta * (1 + vapor / EPS)
    a["basepi"] = pi
    a["basep"] = pressure
    theta += 3 * anomaly
    vapor += 0.007 * anomaly
    rho = pressure / (RD * pi * theta * (1 + vapor / EPS))
    a.update(theta=theta, rho=rho, vapor=vapor, pi=pi)
    for key in ["u", "v", "w", "cloud", "rain", "total"]:
        a[key] = np.zeros(shape)
    return {k: v.astype("f") if v.dtype != np.uint32 else v for k, v in a.items()}


def stage(dt, dx, dz, *, upwind=False, horizontal_self_upwind=False):
    g = Graph(
        " ".join(STATE + BASE) + " background basegas basepi basep top bottom",
        "west east south north below above",
    )
    (
        rho,
        theta,
        vapor,
        cloud,
        rain,
        u,
        v,
        w,
        old,
        ot,
        ov,
        oc,
        orain,
        ou,
        over,
        ow,
        background,
        basegas,
        basepi,
        basep,
        top,
        bottom,
        west,
        east,
        south,
        north,
        below,
        above,
    ) = g.inputs()
    axes = [(west, east, dx), (south, north, dx), (below, above, dz)]
    velocity = [u, v, w]  # faces on the positive side of each cell

    def mean(x, side):
        return 0.5 * (x + x.at(side))

    def previous(x, side):
        return x.at(side) * (1 - bottom) if side is below else x.at(side)

    mass = [mean(rho, hi) * s for s, (_, hi, _) in zip(velocity, axes)]

    def divergence(flux):
        return sum((f - previous(f, lo)) / h for f, (lo, _, h) in zip(flux, axes))

    newrho = old - dt * divergence(mass)

    def transport(q, q0, positive=True):
        # Upwind water fluxes; centered heat flux.
        flux = []
        for f, (_, hi, _) in zip(mass, axes):
            if positive:
                flux.append(f.positive() * q - (-f).positive() * q.at(hi))
            else:
                flux.append(f * mean(q, hi))
        result = (old * q0 - dt * divergence(flux)) / newrho
        return result.positive() if positive else result

    def eos(r, t, q):
        ratio = r * t * (1 + q / EPS) / basegas
        return ratio, ratio.power(RD / (CP - RD))

    ratio, exner = eos(rho, theta, vapor)
    perturb = basep * (ratio * exner - 1)
    density = rho * (1 + vapor + cloud + rain)
    center = [0.5 * (s + previous(s, lo)) for s, (lo, _, _) in zip(velocity, axes)]

    def momentum(axis, start):
        _, face, width = axes[axis]
        s = velocity[axis]
        accel = (perturb - perturb.at(face)) / width
        if axis == 2:
            accel -= G * mean(density - background, face)
        accel = accel / mean(density, face)
        for d, (lo, hi, h) in enumerate(axes):
            adv = s if axis == d else mean(center[d], face)
            # Diagnostic control: change only u du/dx and v dv/dy.
            if upwind or (horizontal_self_upwind and axis == d and axis < 2):
                # Donor-cell advection for sharp wind shear in analyzed fields.
                # The lower wall is impermeable with free tangential slip.
                left = previous(s, lo) if axis == 2 else s.at(lo)
                accel -= (
                    adv.positive() * (s - left) - (-adv).positive() * (s.at(hi) - s)
                ) / h
            else:
                accel -= adv * (s.at(hi) - previous(s, lo)) / (2 * h)
        value = start + dt * accel
        return value * (1 - top) if axis == 2 else value

    t = transport(theta, ot, False)
    q = transport(vapor, ov)
    return g.finish(
        {
            "rho": newrho,
            "theta": t,
            "vapor": q,
            "cloud": transport(cloud, oc),
            "rain": transport(rain, orain),
            "u": momentum(0, ou),
            "v": momentum(1, over),
            "w": momentum(2, ow),
            "pi": basepi * eos(newrho, t, q)[1],
        }
    )
