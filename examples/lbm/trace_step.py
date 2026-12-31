"""Trace the same 5 × 3 lattice through NumPy, standalone TE and optional SQL."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from lbm import C, W, graph, setup, solve

SPEED, LENGTH, RE = 0.05, 1, 0.5
OMEGA = 1 / (0.5 + 3 * SPEED * LENGTH / RE)


def sql_step(links, inlet, start):
    """Embed all inputs so the generated query also runs on its own."""

    def literal(a, dtype):
        values = ", ".join(map(str, a.ravel().tolist()))
        return f"[{values}]::FixedArray({a.size}, {dtype})"

    source = graph(start.size // 9, OMEGA, shared=False)
    return f"""SET allow_experimental_fixed_array_type = 1;
CREATE TABLE no_weights (position UInt32, tensor Array(Float32))
ENGINE = MergeTree ORDER BY position;

WITH
    {literal(links, "UInt32")} AS links,
    {literal(inlet, "Float32")} AS inlet,
    {literal(start, "Float32")} AS f,
    '{source}' AS step_graph
SELECT tensorGraphEvaluate(step_graph, 'no_weights', links, inlet, f).1 AS next_f
FORMAT JSONEachRow;
"""


def main(gpu, clickhouse):
    solid = np.zeros((3, 5), dtype=bool)
    solid[1, 1] = True
    links, inlet, start = setup(solid, SPEED)
    Path("step.te").write_text(graph(solid.size, OMEGA) + "\n")
    Path("step.sql").write_text(sql_step(links, inlet, start))

    # Cell (x=2, y=1). Its west neighbor is solid, its east neighbor is fluid.
    indices = links[:, 1, 2]
    assert indices[1] == 3 * 15 + 7
    assert indices[3] == 3 * 15 + 8
    p = np.concatenate([start.ravel(), inlet])[indices].astype(float)
    rho = p.sum()
    u, v = C.T @ p / rho
    d = C @ [u, v]
    eq = W * rho * (1 + 3 * d + 4.5 * d**2 - 1.5 * (u * u + v * v))
    expected = p + OMEGA * (eq - p)

    result = []
    solve(solid, SPEED, RE, LENGTH, 1, 1, lambda _, f: result.append(f.copy()), gpu)
    actual = result[0][:, 1, 2]
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
    print(f"rho={rho:.7f} u={u:.7f} v={v:.7f} omega={OMEGA:g}")
    print("i  source    incoming  equilibrium   TE output")
    for i in range(9):
        print(f"{i}  {indices[i]:6d}  {p[i]:10.7f}  {eq[i]:11.7f}  {actual[i]:10.7f}")

    if clickhouse:
        import json

        with tempfile.TemporaryDirectory(dir=".") as db:
            raw = subprocess.check_output(
                [
                    os.getenv("CLICKHOUSE", "clickhouse"),
                    "local",
                    "--path",
                    db,
                    "--queries-file",
                    "step.sql",
                ]
            )
        values = np.array(json.loads(raw)["next_f"], dtype=np.float32)
        np.testing.assert_allclose(values, result[0].ravel(), rtol=0, atol=1e-7)
        print("ClickHouse matched all 135 values within 1e-7.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--clickhouse", action="store_true")
    args = parser.parse_args()
    main(args.gpu, args.clickhouse)
