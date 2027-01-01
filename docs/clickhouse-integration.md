# ClickHouse integration

Suppose a table holds one feature vector per observation. You want to
filter observations by time, score each vector with the same model and
count the predictions by region. You can do all three in one SQL query.
ClickHouse reads the columns and groups the rows. Tensor Engine computes
the scores in batches inside the ClickHouse process. No client has to
download the feature table or send predictions back.

```mermaid
flowchart LR
    B["ClickHouse<br/>filter observations by time"] --> C["Tensor Engine<br/>score a batch"]
    W["Shared weights"] --> C
    C --> D["ClickHouse<br/>count by region"]
```

Install the ClickHouse binary with Tensor Engine linked in on each server.
ClickHouse distributes SQL work between servers. Each Tensor Engine instance
uses only the CPU and GPUs attached to its own server. GPU indices are
local to that server. The current [CUDA integration](clickhouse/gpu.md)
selects device 0.

## Verify the installation

These examples target the experimental
[`fixed-array-gpu` fork](https://github.com/knoguchi/ClickHouse/tree/fixed-array-gpu).
Use its ClickHouse binary with `ENABLE_TENSOR_ENGINE=ON`. Building only
the Rust library leaves an installed server unchanged. Start on CPU.
[GPU setup](clickhouse/gpu.md) is optional.

If you already have a matching binary, skip the build. For a developer
build, follow the [ClickHouse build prerequisites](https://clickhouse.com/docs/development/build)
and use the fork with its submodules. Run these commands from the root
of a fresh `fixed-array-gpu` checkout.

```sh
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DENABLE_RUST=ON -DENABLE_TENSOR_ENGINE=ON
cmake --build build --target clickhouse
cd build
```

The fork pins a Tensor Engine revision under `contrib/tensor-engine`.
For a different revision check the C header against the adapter and
rebuild both together. See [how to measure a query](clickhouse/performance.md#reproduce-the-comparison).

Use one session in an empty scratch database. For a local CPU run, start
the fork's binary from its build directory with a fresh data path.

```sh
./programs/clickhouse local --path "$(mktemp -d)"
```

First check for both functions. An empty result or a missing name means
you should check the binary before continuing.

```sql
SELECT name FROM system.functions
WHERE name IN ('einsum', 'tensorGraphEvaluate')
ORDER BY name;

SET allow_experimental_fixed_array_type = 1, fuse_tensor_functions = 1;

SELECT einsum(
    'k,kj->j',
    [1, 2, 3]::FixedArray(3, Float32),
    [[1, 0], [0, 1], [1, 1]]::FixedArray(3, 2, Float32)
) AS scores;
```

Expect `[4,5]`. The first column picks elements 1 and 3, giving
`1 + 3 = 4`. The second picks elements 2 and 3, giving `2 + 3 = 5`.
This checks the SQL result. A constant expression alone cannot tell you
where a table query will run.

## Choose a path

| Goal | Continue here |
| --- | --- |
| Understand the boundary between SQL and tensor operations | [Follow a query](clickhouse/architecture.md) |
| Create the two example rows and learn the shape notation | [Store tensors](clickhouse/storage.md) |
| Compute scores and inspect the plan | [Use array functions](clickhouse/sql.md) |
| Load a classifier from a table and iterate a state | [Run explicit graphs](clickhouse/graphs.md) |
| Enable CUDA and check memory use | [Run on a GPU](clickhouse/gpu.md) |
| Apply a spatial filter to a grid or run Granite | [Applications](clickhouse/applications.md) |
| Decide when to use a graph | [Performance and limits](clickhouse/performance.md) |

For the hands-on path, keep the settings above and work through storage,
SQL and explicit graphs in order. The grid example has its own input data.
