"""Independent checks of the pressure force, walls, hydrostatic rest and water budget."""

import unittest

import numpy as np

from dynamics import BASE, CP, RD, STATE, initial, stage
from graph import Runner
from run import simulate


class Dynamics(unittest.TestCase):
    def test_pressure(self):
        a = initial((8, 8, 16), 1000, 500, False)
        # At rest, changing theta at fixed density changes pressure by a
        # known factor. The only horizontal tendency is -grad(p)/density.
        a["theta"][:, :, 7] *= 1.01
        a.update({old: a[k] for old, k in zip(BASE, STATE)})
        run = Runner(stage(0.5, 1000, 500), a)
        try:
            out = run(a)
        finally:
            run.close()
        density = a["rho"] * (1 + a["vapor"])
        expected = (
            0.5
            * a["basep"][:, :, 7]
            * (1.01 ** (CP / (CP - RD)) - 1)
            / 1000
            / density[:, :, 7]
        )
        np.testing.assert_allclose(out["u"][:, :, 7], expected, rtol=5e-5)
        np.testing.assert_allclose(out["u"][:, :, 6], -expected, rtol=5e-5)
        np.testing.assert_array_equal(out["v"], 0)
        np.testing.assert_array_equal(out["w"][-1], 0)

    def test_rest(self):
        a = simulate(initial((16, 8, 8), 1000, 500, False), 100, 0.5, 1000, 500)
        for k in ("u", "v", "w"):
            self.assertLess(abs(a[k]).max(), 0.001)
        np.testing.assert_array_equal(a["total"], 0)

    def test_rain(self):
        a = simulate(initial((16, 16, 16), 1000, 500), 1200, 0.5, 1000, 500)
        self.assertGreater(a["total"].max(), 0)
        self.assertGreater(a["cloud"].max(), 0)


if __name__ == "__main__":
    unittest.main()
