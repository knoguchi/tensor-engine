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
The KV cache belongs to one sequence. The immutable model weights can be
shared across queries.
