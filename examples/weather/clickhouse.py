"""Run identical TE stages in ClickHouse and compare every saved field."""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from dynamics import BASE, STATE, initial, stage
from kessler import physics
from run import simulate

DT, DX, DZ = 0.5, 1000, 500
KEYS = STATE + ["pi", "total"]


def sql(a, steps):
    n = a["rho"].size
    cols = ", ".join(
        f"{k} FixedArray({n}, {'UInt32' if a[k].dtype == np.uint32 else 'Float32'})"
        for k in a
    )
    yield "SET allow_experimental_fixed_array_type=1, max_threads=1"
    yield "CREATE TABLE no_weights (position UInt32, tensor Array(Float32)) ENGINE=MergeTree ORDER BY position"
    yield f"CREATE TABLE current_state ({cols}) ENGINE=Memory"
    yield f"INSERT INTO current_state SELECT * FROM file('initial.bin', RowBinary, '{cols}')"
    yield "CREATE TABLE snapshots ENGINE=Memory AS SELECT toUInt32(0) AS tick, * FROM current_state LIMIT 0"
    yield "INSERT INTO snapshots SELECT 0, * FROM current_state"

    source = "current_state"
    tables = []
    for i, graph in enumerate(
        [stage(DT / d, DX, DZ) for d in (3, 2, 1)] + [physics(DT, DZ)]
    ):
        args = [k[4:] if i == 0 and k in BASE else k for k in graph.fields + graph.maps]
        call = f"tensorGraphEvaluate('{graph.source}', 'no_weights', {', '.join(args)})"
        fields = [
            f"r.{graph.outputs.index(k) + 1} AS {k}" if k in graph.outputs else k
            for k in a
        ]
        if i < 3:
            fields += (
                [f"src.{k} AS {old}" for old, k in zip(BASE, STATE)] if not i else BASE
            )
        else:
            fields.append(
                "throwIf(NOT (arrayMax(r.6) < 0.75), 'sedimentation CFL') AS checked"
            )
        select = f"SELECT {', '.join(fields)} FROM (SELECT *, {call} AS r FROM {source}) AS src"
        yield f"CREATE VIEW advance{i} AS {select}"
        source = f"state{i}"
        yield f"CREATE TABLE {source} ENGINE=Memory AS SELECT * FROM advance{i} LIMIT 0"
        tables.append(source)

    for step in range(1, steps + 1):
        for i, table in enumerate(tables):
            yield f"INSERT INTO {table} SELECT * FROM advance{i}"
            yield "TRUNCATE TABLE " + (tables[i - 1] if i else "current_state")
        yield f"INSERT INTO current_state SELECT {', '.join(a)} FROM state3"
        yield "TRUNCATE TABLE state3"
        yield f"INSERT INTO snapshots SELECT {step}, * FROM current_state"
    yield f"SELECT {', '.join(KEYS)} FROM snapshots ORDER BY tick FORMAT RowBinary"


def main(steps=4, spinup=0):
    a = initial((16, 16, 16), DX, DZ)
    if spinup:
        fields = list(a)
        simulate(a, spinup, DT, DX, DZ)
        a = {k: a[k] for k in fields}
    with open("initial.bin", "wb") as f:
        for x in a.values():
            x.tofile(f)
    Path("weather.sql").write_text(";\n".join(sql(a, steps)) + ";\n")
    with tempfile.TemporaryDirectory(dir=".") as data, open("snapshots.bin", "wb") as f:
        subprocess.run(
            [
                os.environ.get("CLICKHOUSE", "clickhouse"),
                "local",
                "--path",
                data,
                "--queries-file",
                "weather.sql",
            ],
            stdout=f,
            check=True,
        )
    shape = a["rho"].shape
    saved = np.fromfile("snapshots.bin", dtype="<f4").reshape(
        steps + 1, len(KEYS), *shape
    )
    for i, row in enumerate(saved):
        if i:
            simulate(a, 1, DT, DX, DZ)
        for k, field in zip(KEYS, row):
            np.testing.assert_array_equal(a[k], field, err_msg=f"step {i} {k}")
    print(
        f"matched {len(saved)} snapshots x {len(KEYS)} fields x {np.prod(shape)} cells"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--spinup", type=int, default=0)
    main(spinup=p.parse_args().spinup)
