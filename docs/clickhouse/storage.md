# Store tensors in columns

Start with the [session settings](../clickhouse-integration.md#verify-the-installation).
A tensor is a rectangular collection of numbers. Its **shape** lists
the length of each axis. A vector has one axis and a matrix has two.

```sql
CREATE TABLE inference_data
(
    id UInt64,
    features FixedArray(3, Float32)
)
ENGINE = MergeTree ORDER BY id;

INSERT INTO inference_data VALUES (1, [1, 2, 3]), (2, [1, 5, 0]);

SELECT id, features, features[1] AS first, toTypeName(features) AS type
FROM inference_data ORDER BY id;
```

| id | features | first | type |
| ---: | --- | ---: | --- |
| 1 | [1,2,3] | 1 | FixedArray(3, Float32) |
| 2 | [1,5,0] | 1 | FixedArray(3, Float32) |

## What the dimensions mean

```mermaid
flowchart TB
    subgraph B["Example block of two SQL rows"]
        A["id 1 · features 1, 2, 3"]
        C["id 2 · features 1, 5, 0"]
    end
    A --> X["One input batch<br/>two tensors of shape [3]"]
    C --> X
    X --> M["Matrix product"]
    W["One shared matrix<br/>shape [3, 2]"] --> M
    M --> R["Two results<br/>each of shape [2]"]
```

The batch size is separate from the shape. Ten thousand more rows do
not change the declaration of `features`. ClickHouse chooses block sizes
during execution. An adapter can process part of a block in one call.

| SQL type | Meaning in one row |
| --- | --- |
| `Array(Float32)` | A vector whose length may vary by row |
| `FixedArray(3, Float32)` | Exactly three values |
| `FixedArray(3, 2, Float32)` | Three rows of two values each |
| `FixedArray(4, 4, Float32)` | A grid with four rows and four columns |

A fixed shape lets ClickHouse check matrix dimensions during analysis.
For example, the length-three vector above needs three rows in its
weight matrix. A literal matrix is shared across the batch. In the
[weight table](graphs.md) the same matrix is stored as six numbers in
row-major order, with its shape declared in the graph.

For ordinary `Array(Float32)` or `Array(Float64)` columns, the fork offers
`fuse_tensor_functions_of_arrays` (off by default). With fusion enabled,
a block qualifies when every row of each participating column has the
same shape. Unequal lengths take the ordinary array path. Explicit graphs
have their own [batching rules](graphs.md#how-rows-are-batched).

Next, [compute scores in SQL](sql.md).
