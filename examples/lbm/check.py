"""Independent floating-point check and wake period measurement."""

import numpy as np
from lbm import OPP, C, W, setup, solve


def check(gpu):
    y, x = np.indices((40, 96))
    solid = (x - 28) ** 2 + (y - 20) ** 2 < 16
    _, inlet, start = setup(solid, 0.075)
    state = start.astype(float)
    omega = 1 / (0.5 + 3 * 0.075 * 8 / 50)

    def compare(step, f):
        nonlocal state
        streamed = []
        for k, (dx, dy) in enumerate(C):
            a = np.roll(state[k], (dy, dx), (0, 1))
            reflect = np.roll(solid, (dy, dx), (0, 1))
            a[reflect] = state[OPP[k], reflect]
            a[solid] = state[k, solid]
            a[:, 0] = inlet[k]
            a[:, -1] = a[:, -2]
            streamed.append(a)
        s = np.asarray(streamed)
        rho = s.sum(0)
        u = np.einsum("ij,ikl->jkl", C, s) / rho
        cu = np.einsum("ij,jkl->ikl", C, u)
        eq = W[:, None, None] * rho * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * (u * u).sum(0))
        state = s + omega * (eq - s)
        np.testing.assert_allclose(f, state, rtol=0, atol=4e-6)

    solve(solid, 0.075, 50, 8, 40, 1, compare, gpu)
    print("40 steps vs Float64 passed", "GPU" if gpu else "CPU")


def period():
    a = np.load("cylinder.npz")
    t, v = a["history"][:, :2].T
    t, v = t[t >= 10000], v[t >= 10000]
    idx = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    z = t[idx] - v[idx] * np.diff(t)[idx] / np.diff(v)[idx]
    cycles = np.diff(z)
    st = a["length"] / (a["speed"] * cycles.mean())
    print(
        "cycles, mean period, standard deviation, St",
        len(cycles),
        cycles.mean(),
        cycles.std(),
        st,
    )
    if len(cycles) < 8 or not 0.15 < st < 0.18 or cycles.std() / cycles.mean() > 0.05:
        raise ValueError("unexpected wake period")
    return len(cycles), st


if __name__ == "__main__":
    import sys

    check(False)
    if "--gpu" in sys.argv:
        check(True)
    if "--steps-only" not in sys.argv:
        period()
