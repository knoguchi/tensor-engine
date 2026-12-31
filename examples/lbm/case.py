import time

import numpy as np

from lbm import solve, velocity


def run(name, mask, speed, re, length, steps, interval, probe):
    tic = time.monotonic()
    history = []
    print(name, mask.shape, speed, re, length, steps, flush=True)
    with open(name + ".bin", "wb") as output:

        def sample(i, f):
            u, v = velocity(f)
            rho = f.sum(0)
            if rho.min() < 0.8 or rho.max() > 1.2:
                raise RuntimeError((i, rho.min(), rho.max()))
            history.append([i, v[probe] / speed, rho.min(), rho.max()])
            if i % 2000 == 0:
                print(i, history[-1], round(time.monotonic() - tic, 2), flush=True)
            if i > steps - interval * 240:
                np.array([u, v], dtype="<f4").tofile(output)

        solve(mask, speed, re, length, steps, interval, sample)
    np.savez(
        name + ".npz",
        history=history,
        mask=mask,
        speed=speed,
        re=re,
        length=length,
        interval=interval,
    )
    print("seconds", time.monotonic() - tic, flush=True)


if __name__ == "__main__":
    y, x = np.indices((240, 448))
    run(
        "cylinder",
        (x - 108) ** 2 + (y - 120) ** 2 < 9**2,
        0.075,
        100,
        18,
        28000,
        40,
        (120, 180),
    )
