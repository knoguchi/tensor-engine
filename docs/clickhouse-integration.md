# ClickHouse integration

Tensor Engine is built for ClickHouse. The `fixed-array-gpu` branch of the
[ClickHouse fork](https://github.com/knoguchi/ClickHouse/tree/fixed-array-gpu)
stores tensors in the type `FixedArray` and computes the ordinary functions of
arrays with this engine, on the CPU or on a CUDA device. It calls the
[C API](../tensor-engine/docs/c-api.md). Building the Rust workspace alone
does not change a running server.

| ClickHouse | Tensor Engine |
| --- | --- |
| A block of rows | A batch with one tensor per row |
| `FixedArray(3, Float32)` | A tensor of shape `[3]` |
| A constant argument, such as a matrix of weights | A constant batch, which stays on the device for the next queries |
| Column files with the codecs `ALP` and `T64` | [Blocks decoded in device memory](../tensor-engine/docs/c-api.md#decode-columns) |
| Threads of a query | Independent calls, each on the thread of its caller |

## Verify the installation

Use a build of the fork with Tensor Engine enabled. In a fresh ClickHouse
session, try a product small enough to check by hand.

```sql
SET allow_experimental_fixed_array_type = 1;

SELECT einsum(
    'k,kj->j',
    [1, 2, 3]::FixedArray(3, Float32),
    [[1, 0], [0, 1], [1, 1]]::FixedArray(3, 2, Float32)
) AS scores;
```

The expected value is `[4,5]`. The shape in the column type lets the planner
check the inner dimensions before reading any rows.

## Use the functions of arrays

There is no separate language for tensors in SQL. ClickHouse translates nested
functions of arrays into one graph. This query adds a bias to a product:

```sql
CREATE TABLE inference_data (id UInt64, features FixedArray(3, Float32))
ENGINE = MergeTree ORDER BY id;

INSERT INTO inference_data VALUES (1, [1, 2, 3]), (2, [1, 5, 0]);

SELECT
    id,
    arrayMap(
        (s, b) -> s + b,
        einsum('k,kj->j', features, [[1, 0], [0, 1], [1, 1]]::FixedArray(3, 2, Float32)),
        [2, 0]::FixedArray(2, Float32)
    ) AS scores
FROM inference_data
ORDER BY id;
```

| id | scores |
| --- | --- |
| 1 | [6,5] |
| 2 | [3,5] |

Put `EXPLAIN` before the query to see what the engine computes. The node
`Tensor Engine` lists the operators of the graph, here `matmul → add`. The
[design document](https://github.com/knoguchi/ClickHouse/blob/fixed-array-gpu/src/Functions/TENSORS.md)
of the fork lists the functions that can be part of a graph.

## Run a graph

`tensorGraphEvaluate` runs a graph in the
[graph language](../tensor-engine-ir/docs/graph-language.md), such as a whole
model. It is an experimental function. Store the shared tensors in a table with
their position in the graph and their elements, row by row. The graph declares
their shapes. The example uses `inference_data` from above.

```sql
CREATE TABLE classifier (position UInt32, tensor Array(Float32))
ENGINE = MergeTree ORDER BY position;

INSERT INTO classifier VALUES (0, [1, 0, 0, 1, 1, 1]), (1, [2, 0]);

WITH
    '(graph
       (shared weights Float32 (3 2))
       (shared bias Float32 (2))
       (per_row features Float32)
       (let* ((scores (add (matmul features weights) bias)))
         (output (softmax scores) (top_k_indices scores 1))))' AS graph,
    tensorGraphEvaluate(graph, 'classifier', features) AS prediction
SELECT id, prediction.1 AS probabilities, prediction.2[1] AS class
FROM inference_data
ORDER BY id;
```

| id | Probabilities (rounded) | Class |
| --- | --- | --- |
| 1 | [0.7311, 0.2689] | 0 |
| 2 | [0.1192, 0.8808] | 1 |

The function returns a tuple in graph output order. ClickHouse arrays start
at one, so `prediction.2[1]` reads the first index. The graph numbers classes
from zero.

## Run a loop

A graph can contain a [loop](../tensor-engine-ir/docs/graph-language.md#loops).
`tensorGraphEvaluate` then runs all steps in one call. This one doubles a matrix
as often as `steps` says and collects the result of each step.

```sql
CREATE TABLE doubling (position UInt32, tensor Array(Float32))
ENGINE = MergeTree ORDER BY position;

INSERT INTO doubling VALUES (0, [2, 0, 0, 2]);

WITH
    '(graph
       (shared w Float32 (2 2))
       (per_row x Float32)
       (per_row steps UInt32)
       (loop steps ((state x))
         (let* ((new (matmul state w)))
           (next new)
           (collect new))))' AS graph
SELECT
    number AS id,
    tensorGraphEvaluate(
        graph,
        'doubling',
        [[1, 3]]::FixedArray(1, 2, Float32),
        [number]::Array(UInt32)
    ).1 AS result
FROM numbers(1, 3)
ORDER BY id;
```

| id | result |
| --- | --- |
| 1 | [[2,6]] |
| 2 | [[2,6],[4,12]] |
| 3 | [[2,6],[4,12],[8,24]] |

The number of steps can differ between rows, so ClickHouse computes the rows of
such a graph one by one. A query can be cancelled between steps.

`arrayFold` over `FixedArray` states becomes such a loop too, without a graph in
the query. A recursive CTE with one call per step is slower, because each step
copies the state to a column and back.

## Use a GPU

Build ClickHouse with `ENABLE_GPU` and set `enable_tensor_engine_gpu` in the
server configuration. The queries stay the same. Without a CUDA device they run
on the CPU. Between `WHERE` and `GROUP BY`, graphs of `Float32` tensors read and
write device memory, so the values do not return to the host.

## Batch compatible rows

A host adapter groups compatible input shapes into a batch, resolves output
sizes, and passes column buffers to the engine. A constant input can be stored
once for the whole batch. A shape change requires new output descriptors.
Keep weight storage alive until the last model using it is released.

## Run Granite

The [`tensor-run` branch of clickhouse-llm](https://github.com/knoguchi/clickhouse-llm/tree/tensor-run)
generates text with Granite in SQL. Its README explains how to load a model.
The branch still calls `tensorGraphEvaluate` by its earlier name, `tensor_run`.
The KV cache belongs to one sequence. The immutable model weights can be
shared across queries.
