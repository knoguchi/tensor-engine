"""Replay the same D2Q9 steps in ClickHouse and verify the saved populations."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from lbm import graph, setup, solve


def replay(solid, speed, re, length, steps, interval):
    links, inlet, start = setup(solid, speed)
    n = start.size
    fields = f"links FixedArray({n},UInt32), inlet FixedArray(9,Float32), f FixedArray({n},Float32)"
    with open("initial.bin", "wb") as f:
        for a in [links, inlet, start]:
            a.tofile(f)
    source = graph(solid.size, 1 / (0.5 + 3 * speed * length / re), shared=False)
    sql = [
        "SET allow_experimental_fixed_array_type=1, max_threads=1",
        "CREATE TABLE no_weights (position UInt32, tensor Array(Float32)) ENGINE=MergeTree ORDER BY position",
        f"CREATE TABLE lattice ({fields}) ENGINE=Memory",
        f"INSERT INTO lattice SELECT * FROM file('initial.bin', RowBinary, '{fields}')",
        "CREATE TABLE scratch AS lattice ENGINE=Memory",
        f"CREATE TABLE samples (tick UInt32, f FixedArray({n},Float32)) ENGINE=Memory",
        f"CREATE VIEW advance AS SELECT links,inlet,tensorGraphEvaluate('{source}', 'no_weights', links, inlet, f).1 AS result FROM lattice",
    ]
    for step in range(1, steps + 1):
        sql.extend(
            [
                "INSERT INTO scratch SELECT * FROM advance",
                "TRUNCATE TABLE lattice",
                "INSERT INTO lattice SELECT * FROM scratch",
                "TRUNCATE TABLE scratch",
            ]
        )
        if step % interval == 0 or step == steps:
            sql.append(f"INSERT INTO samples SELECT {step},f FROM lattice")
    sql.append("SELECT f FROM samples ORDER BY tick FORMAT RowBinary")
    Path("wind.sql").write_text(";\n".join(sql) + ";\n")
    with tempfile.TemporaryDirectory(dir=".") as db, open("samples.bin", "wb") as out:
        subprocess.run(
            [
                os.environ.get("CLICKHOUSE", "clickhouse"),
                "local",
                "--path",
                db,
                "--queries-file",
                "wind.sql",
            ],
            stdout=out,
            check=True,
        )
    with open("samples.bin", "rb") as f:

        def compare(step, pop):
            saved = np.fromfile(f, "<f4", n).reshape(start.shape)
            np.testing.assert_array_equal(pop, saved, err_msg=f"step {step}")

        solve(solid, speed, re, length, steps, interval, compare, gpu=False)
        assert not f.read(1)
    print("exact match", solid.shape, steps, interval)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--angle", type=float)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--interval", type=int, default=8)
    args = p.parse_args()
    if args.steps < 1 or args.interval < 1:
        p.error("steps and interval must be positive")
    if args.angle is None:
        y, x = np.indices((64, 128))
        replay(
            (x - 32) ** 2 + (y - 32) ** 2 < 25,
            0.075,
            100,
            10,
            args.steps,
            args.interval,
        )
    else:
        from wing import wing

        replay(
            wing(args.angle, 48, (96, 256)), 0.07, 400, 48, args.steps, args.interval
        )
