"""Initialize only a fresh, isolated server."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clickhouse"))
import measure

conn = measure.connect()
rows = int(os.environ.get("TE_BENCH_ROWS", "1024"))
assert rows in (1, 1024)
for sql in (
    "CREATE TABLE te80_weights (position UInt32, tensor Array(Float32)) ENGINE=MergeTree ORDER BY position",
    "INSERT INTO te80_weights SELECT 0,arrayMap(i -> toFloat32(i % 513 = 0),range(262144))",
    "CREATE TABLE te80_input (x FixedArray(512,Float32)) ENGINE=Memory",
    f"INSERT INTO te80_input SELECT arrayWithConstant(512,toFloat32(number + {int(rows == 1)}))::FixedArray(512,Float32) FROM numbers({rows})",
):
    measure.execute(conn, sql)
conn.close()
