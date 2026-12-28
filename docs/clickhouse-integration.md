# ClickHouse integration

The [ClickHouse fork](https://github.com/knoguchi/ClickHouse/tree/tensor-type)
provides the SQL type and functions. This repository supplies the engine and
its [C API](../tensor-engine/docs/c-api.md). Building the Rust workspace alone
does not install SQL functions in a running server.

## Verify the installation

Use a build of the fork with Tensor Engine enabled. In a fresh ClickHouse
session, try a product small enough to check by hand.

```sql
SET allow_experimental_tensor_type = 1;

SELECT matmul(
    [1, 2, 3]::Tensor(Float32, [3]),
    [[1, 0], [0, 1], [1, 1]]::Tensor(Float32, [3, 2])
) AS scores;
```

The expected value is `[4, 5]`. The shape in the column type lets the planner
check the inner dimensions before reading any rows.

## Run a graph

The graph below declares two shared tensors of different shapes. Store them
in a variable-shape column. Each value contains its shape and flat data.
The positions match the order of the `shared` declarations.

```sql
CREATE TABLE classifier (position UInt32, tensor Tensor(Float32))
ENGINE = MergeTree ORDER BY position;

INSERT INTO classifier VALUES
    (0, ([3, 2], [1, 0, 0, 1, 1, 1])),
    (1, ([2], [2, 0]));

CREATE TABLE inference_data (id UInt64, features Tensor(Float32, [3]))
ENGINE = MergeTree ORDER BY id;

INSERT INTO inference_data VALUES (1, [1, 2, 3]), (2, [1, 5, 0]);

WITH
    '(graph
       (shared weights Float32 (3 2))
       (shared bias Float32 (2))
       (per_row features Float32)
       (let* ((scores (add (matmul features weights) bias)))
         (output (softmax scores) (top_k_indices scores 1))))' AS graph,
    tensor_run(graph, 'classifier', features) AS prediction
SELECT id, prediction.1.data AS probabilities, prediction.2.data[1] AS class
FROM inference_data
ORDER BY id;
```

| id | Probabilities (rounded) | Class |
| --- | --- | --- |
| 1 | [0.7311, 0.2689] | 0 |
| 2 | [0.1192, 0.8808] | 1 |

`tensor_run` returns a tuple in graph output order. ClickHouse arrays start
at one, so `data[1]` reads the first index. The graph numbers classes from zero.
See the [graph language](../tensor-engine-ir/docs/graph-language.md) for the
shape and type rules.

## Run a loop

A graph can contain a [loop](../tensor-engine-ir/docs/graph-language.md#loops).
`tensor_run` then runs all steps in one call. This one doubles a vector as often
as `steps` says and collects the result of each step.

```sql
CREATE TABLE doubling (position UInt32, tensor Tensor(Float32))
ENGINE = MergeTree ORDER BY position;

INSERT INTO doubling VALUES (0, ([2, 2], [2, 0, 0, 2]));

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
    tensor_run(
        graph,
        'doubling',
        ([1, 2], [1, 3])::Tensor(Float32),
        ([1], [number])::Tensor(UInt32)
    ).1.data AS result
FROM numbers(1, 3)
ORDER BY id;
```

| id | result |
| --- | --- |
| 1 | [2, 6] |
| 2 | [2, 6, 4, 12] |
| 3 | [2, 6, 4, 12, 8, 24] |

The number of steps can differ between rows, so ClickHouse computes the rows of
such a graph one by one. A query can be cancelled between steps.

In SQL alone, a recursive CTE does the same with one call of `tensor_run` per
step. Each step then copies the state to a column and back, which is slower.

## Use a GPU

Build the `tensor-engine-gpu` branch of the fork with CUDA support and set
`enable_tensor_engine_gpu` to `true` in the server configuration. The SQL and the
graphs stay the same. `tensor_run` then runs whole models on the device. See the
[C API](../tensor-engine/docs/c-api.md#select-a-gpu) for what still uses the CPU.

## Batch compatible rows

A host adapter groups compatible input shapes into a batch, resolves output
sizes, and passes column buffers to the engine. A constant input can be stored
once for the whole batch. A shape change requires new output descriptors.
Keep weight storage alive until the last model using it is released.

## Run Granite

Follow the [model loading instructions](https://github.com/knoguchi/clickhouse-llm/tree/tensor-run#generation-with-tensor_run)
for the separate example project. Its initial `load` step reads Parquet files
and uses `EmbeddedRocksDB` for model settings. The `load-tensors` step reads
weights as `RowBinary` and graph text as `RawBLOB`. The classifier above
requires neither loader.

In the [recursive query](https://github.com/knoguchi/clickhouse-llm/blob/tensor-run/sql/tensor.sql),
the first call takes the prompt and an empty KV cache. Each subsequent call
takes the previous token and cache. The recursive CTE controls termination.
This project does not use a [loop in the graph](#run-a-loop) yet.
The KV cache belongs to one sequence. The immutable model weights can be
shared across queries.
