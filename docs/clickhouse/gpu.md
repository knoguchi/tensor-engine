# Run on a GPU

Start with the [CPU example](../clickhouse-integration.md#verify-the-installation).
On a Linux server with a compatible NVIDIA driver, use a ClickHouse
build with both `ENABLE_TENSOR_ENGINE=ON` and `ENABLE_GPU=ON`.
The [fork's build rules](https://github.com/knoguchi/ClickHouse/blob/fixed-array-gpu/contrib/tensor-engine-cmake/CMakeLists.txt)
enable CUDA in the linked Rust library. A separate Rust build on disk
does not upgrade the server.

## Enable CUDA for tensor functions

Add this fragment to the server's `config.d` directory and restart the
test server. This is a server setting. Run the same SQL through a
client connected to that server.

```xml
<clickhouse>
    <enable_tensor_engine_gpu>1</enable_tensor_engine_gpu>
</clickhouse>
```

The [server](https://github.com/knoguchi/ClickHouse/blob/fixed-array-gpu/programs/server/Server.cpp)
can select CUDA device 0 for tensor functions. With this setting on,
a binary built without GPU or Tensor Engine support refuses to start.
If device selection fails in the ordinary tensor path, computation
can continue on CPU. Check the server log and the query counters.

## Where copies occur

```mermaid
flowchart TD
    H["Host columns"] --> B["Host batch API"]
    B --> CPU["CPU computation"]
    B --> U["Upload inputs"]
    U --> G["CUDA graph operations"]
    G --> D["Download results"]
    D --> O["Host columns"]
    CPU --> O
    subgraph P["Eligible ClickHouse GPU aggregation pipeline"]
        I["Device columns"] --> T["Tensor graph on device"]
        T --> A["GPU aggregation"]
    end
    A --> R["Return groups"]
```

The upper paths use the same SQL. CUDA execution can still involve a
host input and a host output. A weight used repeatedly may remain on the
device while per-row data changes.

The lower path requires the fork's separate GPU aggregation support.
`allow_experimental_gpu_aggregation` defaults to off. For eligible
MergeTree queries, look for `ReadFromGPUCompressedColumns` and
`GPUAggregating` in the plan. The
[device step](https://github.com/knoguchi/ClickHouse/blob/fixed-array-gpu/src/GPU/QueryPlan/GPUTensorStep.cpp)
checks the tensor graph between filtering and grouping. The checked path
accepts Float32 graph computations and uses device buffers when the
whole graph qualifies. Compressed ALP and T64 blocks can be decoded
on the GPU in the reviewed checkout. This does not imply that SQL
reductions automatically use the standalone
[compressed-block operators](../../tensor-engine-core/docs/tensor-semantics.md#reduce-a-compressed-block).

Unsupported aggregation plans can stay on CPU. A plan accepted for GPU
aggregation can fail without a usable GPU. Leave this option off for
the following test.

## Measure a query

On a server with query logging and the [feature table](storage.md),
run this as a user allowed to inspect the query log. Wait for the log
to flush or use the flush command below if authorized.

```sql
SELECT
    id,
    arrayMap(
        (s, b) -> s + b,
        einsum('k,kj->j', features,
               [[1, 0], [0, 1], [1, 1]]::FixedArray(3, 2, Float32)),
        [2, 0]::FixedArray(2, Float32)
    ) AS scores
FROM inference_data
ORDER BY id
SETTINGS log_queries = 1, log_comment = 'te_guide_scores';

SYSTEM FLUSH LOGS query_log;

SELECT
    query_id,
    query_duration_ms,
    ProfileEvents['TensorEngineCalls'] AS calls,
    ProfileEvents['TensorEnginePeakHostBytes'] AS peak_host,
    ProfileEvents['TensorEnginePeakGPUBytes'] AS peak_gpu
FROM system.query_log
WHERE type = 'QueryFinish'
  AND current_database = currentDatabase()
  AND log_comment = 'te_guide_scores'
ORDER BY event_time_microseconds DESC LIMIT 1;

SELECT metric, value FROM system.metrics
WHERE metric = 'TensorEngineGPUWeightBytes';
```

In our run, both servers returned `[6,5]` and `[3,5]` and recorded
one call. The CPU server reported 16 host bytes and zero GPU bytes.
The CUDA server reported zero host bytes and 40 GPU bytes. Actual
counts depend on block boundaries and the execution plan.

A positive call count confirms that the query called TE. A positive
GPU peak shows tracked device memory use. Neither counter tells you
the placement of every operator. A zero GPU peak alone is inconclusive.

The two peaks are maxima across calls. Host scratch excludes arguments,
results and weights. The GPU peak excludes retained weights. The weight
metric is a server-wide snapshot, so other queries may contribute.
Do not add that snapshot to a query peak to estimate its private memory.

See [performance and limits](performance.md) for a measured comparison.
