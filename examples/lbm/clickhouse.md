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
