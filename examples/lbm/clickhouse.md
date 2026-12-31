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
TE runs the whole trajectory for one row. Here is the structure of the
generated graph with the collision expressions abbreviated.

```text
(loop 32 ((f initial))
  (let* ((s (gather (concat f inlet 0) links 0))
         ...
         (updated ...))
    (next updated)
    (collect (reshape updated 1 221184))))
```

The state f starts from the input column. Each step passes updated to the
next iteration. Reshaping adds a time axis, so collect returns one row per
completed step. The wing query picks four rows using one-based indices.

```sql
INSERT INTO samples
WITH
    '...' AS step_graph,
    tensorGraphEvaluate(step_graph, 'no_weights', links, inlet, f).1 AS history
SELECT sample.1, sample.2
FROM lattice
ARRAY JOIN arrayMap(t -> (t, history[t]), [8, 16, 24, 32]) AS sample;
```

The full query is in wind.sql. The graph collects every step before SQL
selects checkpoints. For the small wing this costs 27 MiB for 32 steps
of Float32 history alone. Increasing --interval reduces the stored samples
but leaves this allocation unchanged. For long runs use the standalone
resident loop, which reads back only the requested steps.

After 32 steps,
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
| 1–5 | The 256 × 96 grid has 24,576 sites. Nine directions occupy 221,184 values. The link map in initial.bin encodes the wing angle. |
| 6–19 | The loop initializes f, gathers upstream populations and slices each direction into a separate field. |
| 20–23 | rho sums the nine fields. u and v divide signed momentum by rho. base is the common speed term. |
| 24–43 | h0 through h8 apply BGK collision. concat packs the new state. next advances the loop and collect saves the frame. |
| 44–48 | The SQL suffix .1 selects the first graph output. ARRAY JOIN emits four snapshots. The final query exports them in binary form. |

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
