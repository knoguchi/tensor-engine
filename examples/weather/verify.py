import ctypes as c
import sys
from pathlib import Path

import numpy as np

from graph import Runner
from kessler import physics


def compare(gpu):
    shape = (16, 32, 32)
    nz, ny, nx = shape
    dt, dz = 5.0, 250.0
    rng = np.random.default_rng(37)
    idx = np.arange(np.prod(shape), dtype=np.uint32).reshape(shape)
    fields = {
        "theta": (299, 315),
        "vapor": (0, 0.024),
        "cloud": (0, 0.004),
        "rain": (0, 0.008),
        "rho": (0.7, 1.2),
        "pi": (0.87, 1),
        "total": (0, 0),
    }
    a = {k: rng.uniform(*bounds, shape).astype("f") for k, bounds in fields.items()}
    for k in ("rain", "cloud", "vapor"):
        a[k][:, :4] = 0
    a.update(
        bottom=(idx < nx * ny).astype("f"),
        top=(idx >= (nz - 1) * nx * ny).astype("f"),
        above=np.roll(idx, -1, axis=0),
        ground=idx % (nx * ny),
    )
    b = {k: x.copy() for k, x in a.items()}
    ref = c.CDLL(str(Path("reference.so").resolve())).reference
    ref.restype = None
    run = Runner(physics(dt, dz), a, gpu)
    for step in range(10):
        ref(
            nx * ny,
            nz,
            c.c_float(dt),
            c.c_float(dz),
            *(c.c_void_p(b[k].ctypes.data) for k in fields),
        )
        out = run(a)
        assert np.max(out.pop("courant")) < 0.75
        a.update(out)
        if step in (0, 9):
            for k, tol in {
                "theta": 0.001,
                "vapor": 3e-7,
                "cloud": 3e-7,
                "rain": 3e-7,
                "total": 1e-5,
            }.items():
                print(step + 1, k, np.max(abs(a[k] - b[k])))
                np.testing.assert_allclose(a[k], b[k], atol=tol, rtol=0)
    print("peak bytes", *run.peak)
    run.close()


if __name__ == "__main__":
    compare("--gpu" in sys.argv)
