"""Uniform dz, one sedimentation substep of WRF v4.6.1 module_mp_kessler."""

from graph import Graph


def physics(dt, dz):
    g = Graph("theta vapor cloud rain rho pi total top bottom", "above ground")
    t, qv, qc, qr, rho, pi, total, top, bottom, above, ground = g.inputs()
    # Sedimentation. At the lid no rain enters. Accumulate mm at the floor.
    rcgs = rho * 0.001
    vt = (
        36.34 * (qr * rcgs).positive().power(0.1364) * (rho.at(ground) / rho).op("sqrt")
    )
    flux = rho * qr * vt
    fallen = qr - (dt / dz) * (flux - flux.at(above) * (1 - top)) / rho
    amount = total + bottom * flux * dt

    # Autoconversion and accretion use the pre-sedimentation rain field.
    factor = 1 / (1 + 2.2 * dt * qr.positive().power(0.875))
    produced = qc * (1 - factor) + factor * 0.001 * dt * (qc - 0.001).positive()
    qc = (qc - produced).positive()
    qr = (fallen + produced).positive()

    # Saturation adjustment and rain evaporation.
    temp = pi * t
    pressure = 1e5 * pi * pi * pi * pi.power(1004 / 287 - 3)
    gamma = 2.5e6 / (1004 * pi)
    delta = temp - 29.65
    es = 611.2 * (17.67 * (temp - 273.15) / delta).op("exp")
    qs = (287 / 461.6) * es / (pressure - es)
    f5 = 17.67 * (273.15 - 29.65) * 2.5e6 / 1004
    prod = (qv - qs) / (1 + pressure / (pressure - es) * qs * f5 / (delta * delta))
    water = rcgs * qr
    evap = dt * (1.6 + 124.9 * water.power(0.2046)) * water.power(0.525)
    evap = (
        evap / (2.55e8 / (pressure * qs) + 5.4e5) * (qs - qv).positive() / (rcgs * qs)
    )
    evap = evap.op("min", (-prod - qc).positive()).op("min", qr)
    cond = prod.op("max", -qc)
    return g.finish(
        {
            "theta": t + gamma * (cond - evap),
            "vapor": (qv - cond + evap).positive(),
            "cloud": qc + cond,
            "rain": qr - evap,
            "total": amount,
            "courant": vt * (dt / dz),
        }
    )
