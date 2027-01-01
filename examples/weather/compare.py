"""Compare the two 600-second coupled runs on the default domain."""

import numpy as np

TOLERANCES = {
    "rho": 5e-5,
    "theta": 0.01,
    "vapor": 1e-5,
    "cloud": 1e-5,
    "rain": 1e-6,
    "u": 0.02,
    "v": 0.02,
    "w": 0.02,
    "pi": 1e-5,
    "total": 1e-5,
}

if __name__ == "__main__":
    import sys

    with (
        np.load("cpu.npz") as cpu,
        np.load(sys.argv[1] if len(sys.argv) > 1 else "cuda.npz") as gpu,
    ):
        for k, tolerance in TOLERANCES.items():
            print(k, np.abs(cpu[k] - gpu[k]).max())
            np.testing.assert_allclose(
                cpu[k], gpu[k], atol=tolerance, rtol=0, equal_nan=False
            )
