# Wind tunnel in SQL

Use [the standalone D2Q9 graph](README.md) from ClickHouse Local on CPU.
The small grids make every distribution easy to compare. This version
demonstrates intermediate storage and does not generate the CUDA movies.

Build the standalone bridge for comparison and set CLICKHOUSE to a binary
supporting FixedArray and tensorGraphEvaluate. In examples/lbm run:

```sh
export CLICKHOUSE=/path/to/clickhouse
python clickhouse.py
for angle in 0 10 20; do
    python clickhouse.py --angle "$angle"
done
```

[The driver](clickhouse.py) writes initial.bin and wind.sql. Each lattice
row holds a UInt32 link map, nine inlet values and a Float32 distribution
field. The generated advance view calls tensorGraphEvaluate with the graph
text and an empty weights table. Links and inlet are ordinary columns here.
One update and checkpoint look like this:

```sql
INSERT INTO scratch SELECT * FROM advance;
TRUNCATE TABLE lattice;
INSERT INTO lattice SELECT * FROM scratch;
TRUNCATE TABLE scratch;
INSERT INTO samples SELECT 8, f FROM lattice;
```

The two scratch tables belong to the temporary database. After 32 steps,
ClickHouse exports samples.bin in step order. All nine populations matched
standalone CPU exactly at steps 8, 16, 24 and 32 on black for a 128 × 64
cylinder case and three 256 × 96 wing cases. The smaller wing has a 48-cell
chord and Re 400. Use --steps and --interval to change the run length and
checkpoint frequency. Each invocation replaces the three generated files.

## Read the generated SQL

Start with `python trace_step.py --clickhouse`. The generated step.sql
contains literal inputs and returns one JSON row. It works without
initial.bin. This command compares all 135 output values with standalone
TE, including [the reflected population](README.md#follow-one-population-through-the-code).
For a larger example run `python clickhouse.py --angle 20` and open
wind.sql in the same directory. Each run replaces the previous case.

| Lines in the 32-step wing query | What to inspect |
|---|---|
| 1–6 | The 256 × 96 grid has 24,576 sites. Nine directions occupy 221,184 values. The link map in initial.bin encodes the wing angle. |
| 7–16 | The view gathers upstream populations and slices each direction into a separate field. |
| 17–20 | rho sums the nine fields. u and v divide signed momentum by rho. base is the common speed term. |
| 21–37 | h0 through h8 apply BGK collision. concat packs the result. The SQL suffix .1 selects the first graph output. |
| 38–169 | Each four-statement block advances one step. The four extra inserts save steps 8, 16, 24 and 32. |
| 170 | The final query writes four snapshots as binary Float32 values. |

To inspect just the eastbound value at (x=100, y=48), replace the last
statement of wind.sql with the following query. Add one for ClickHouse
array indexing. The TE graph itself uses zero-based offsets.

```sql
SELECT tick, f[1 + 24576 + 48 * 256 + 100] AS east
FROM samples ORDER BY tick;
```

Run the edited file from the directory containing initial.bin with a fresh
ClickHouse Local database. The Python verifier expects the original binary
output. Keep the edited version separate.
