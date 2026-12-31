# Performance and limits

The [rain filter](applications.md#filter-a-rain-grid) is useful for
checking both the arithmetic and the cost of overlapping windows.
On black, the same SQL over 128 synthetic grids of 128 × 128 cells
returned **283481856** on every CPU and CUDA run. This checksum forces
the query to consume the filtered values without printing two million
numbers.

| Tensor execution | First query | Median of next 9 | Range of next 9 | TE host peak | TE GPU peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 95 ms | 87 ms | 86–102 ms | 171,085,824 B | 0 B |
| CUDA | 29 ms | 4 ms | 4–16 ms | 512 B | 146,313,216 B |

These are server query times from `system.query_log`, with one TE call
per query. They include ClickHouse processing. Startup, table creation
and inserts are outside the timer. The [counters](gpu.md#measure-a-query)
measure temporary storage. They exclude some allocations, including
retained weights, so they cannot be used as process or device totals.

## Reproduce the comparison

Use a fresh database for each run. Start the server first with
`enable_tensor_engine_gpu` off and then with it on. Use the same binary.
Set up the data in one client session per run.

```sql
SET allow_experimental_fixed_array_type = 1, fuse_tensor_functions = 1,
    max_threads = 1, log_queries = 1;

CREATE TABLE frames (id UInt64, rain FixedArray(128, 128, Float32))
ENGINE = Memory;

INSERT INTO frames
SELECT number,
       arrayMap(r -> arrayMap(c -> toFloat32((r+c+number)%32), range(128)),
                range(128))
FROM numbers(128);
```

Run this SELECT ten times. Use a distinct suffix from 0 to 9 for each
`log_comment`. Exclude the first run when computing the warm median.

```sql
SELECT sum(arraySum(r -> arraySum(r), totals))
FROM
(
    SELECT einsum('ijkl,kl->ij', arraySlidingWindows(rain, [3,3]),
                  [[1,1,1],[1,1,1],[1,1,1]]::FixedArray(3,3,Float32)) AS totals
    FROM frames
)
SETTINGS log_comment = 'te_demo_0';
```

```sql
SYSTEM FLUSH LOGS query_log;

SELECT log_comment, query_duration_ms,
       ProfileEvents['TensorEngineCalls'] AS calls,
       ProfileEvents['TensorEnginePeakHostBytes'] AS peak_host,
       ProfileEvents['TensorEnginePeakGPUBytes'] AS peak_gpu
FROM system.query_log
WHERE type = 'QueryFinish' AND current_database = currentDatabase()
  AND startsWith(log_comment, 'te_demo_')
ORDER BY log_comment;
```

Measured on Linux, Intel Core i7-14700KF and NVIDIA RTX 4070 Ti SUPER.
The verification binary linked [Tensor Engine develop at b0d9cbc](https://github.com/knoguchi/tensor-engine/commit/b0d9cbca693f4952f36ee1ddcb8769b82a39eb02)
with existing GPU-enabled ClickHouse 27.1.1.1 objects from the local
`fixed-array-gpu` checkout based on `6977c8c87f39`, including local
adapter changes. The fork's recorded submodule revision differs.
[Individual observations](../../benchmarks/performance/history/clickhouse-guide/windows.csv)
include the first query. One machine and one shape do not predict the
crossover point for other workloads.

## When a graph can cost more

- Short vectors can take less time in ClickHouse's own loops. Test
  `fuse_tensor_functions = 0` and `1` with the same rows. Verify the
  plans because separate functions can still invoke TE.
- A stride-one 3 × 3 window can use a single cell nine times. The
  128 × 128 input yields 126 × 126 windows. A fully expanded Float32
  batch of windows alone needs about 70 MiB. Check the peak before
  increasing the block size.
- A Float32 graph can round intermediate sums to Float32 where a
  standalone array function would use Float64. Compare floating results
  with a tolerance. The classifier's first probability was 0.7310586
  on CPU and 0.73105854 on CUDA. Both chose class zero.
- The SQL translator recognizes a subset of the
  [backend operations](../backends.md#verified-graph-placement). For
  example, it can convert UInt8 inputs inside a floating graph while
  leaving integer array functions to ClickHouse. See the fork's
  [function list](https://github.com/knoguchi/ClickHouse/blob/fixed-array-gpu/src/Functions/TENSORS.md).

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Unknown function or type | Check the fork, build options and session setting in [installation](../clickhouse-integration.md#verify-the-installation). |
| Weight size mismatch | Match zero-based positions, dtype and element counts to each shared declaration. |
| No tensor node in the plan | Inspect shapes, constant arguments, fusion settings and the supported functions. Try the [table example](sql.md). |
| No rows in the query log | Check logging, database, tag, flush delay and access rights. |
| CUDA is enabled but a query has no GPU peak | Check server logs, the selected plan and whether that operation needs tracked scratch. |
