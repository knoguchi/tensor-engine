"""Check the isolated stencil intervention and independent stage reference."""

import unittest
from contextlib import ExitStack

import numpy as np
from diagnose import Solver
from dynamics import initial


class WeatherControl(unittest.TestCase):
    def test_converging_wind(self):
        a = initial((16, 16, 16), 1000, 500)
        a["u"][:, :, 6:9] = (5, 26, -26)
        point = (6, 7, 7)
        with ExitStack() as stack:
            first = []
            for donor in (False, True):
                te = Solver(stack, a, "cpu", donor)
                control = Solver(stack, a, "numpy64", donor)
                for (stage, x), (name, y) in zip(
                    te.advance(), control.advance(), strict=True
                ):
                    self.assertEqual(stage, name)
                    self.assertEqual(x.keys(), y.keys())
                    for k in x:
                        np.testing.assert_allclose(
                            x[k], y[k], rtol=2e-6, atol=1e-4, equal_nan=False, err_msg=k
                        )
                    if stage == "rk1":
                        first.append(x)
            for k in first[0].keys() - {"u"}:
                np.testing.assert_array_equal(first[0][k], first[1][k])
            # At this face the centered acceleration is +0.403 m/s²,
            # while donor-cell advection contributes -0.546 m/s².
            self.assertAlmostEqual(
                float(first[0]["u"][point] - first[1]["u"][point]), 0.949 / 6, places=5
            )
