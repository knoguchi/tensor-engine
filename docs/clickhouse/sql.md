# Compute scores with array functions

Use the [two feature rows](storage.md). Each row produces two scores.
For features `[a,b,c]`, the matrix gives `[a+c,b+c]`. Add a bias of
`[2,0]` to favor the first score.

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
ORDER BY id;
```

| id | Matrix product | scores |
| ---: | --- | --- |
| 1 | [4,5] | [6,5] |
| 2 | [1,5] | [3,5] |

Read `k,kj->j` from left to right. The vector has axis `k`. The matrix has
axes `k` and `j`. Only `j` survives, so each output sums the products over
`k`. The lambda in `arrayMap` then adds matching entries.

## Inspect the plan

```sql
EXPLAIN
SELECT arrayMap(
    (s, b) -> s + b,
    einsum('k,kj->j', features,
           [[1, 0], [0, 1], [1, 1]]::FixedArray(3, 2, Float32)),
    [2, 0]::FixedArray(2, Float32)
) AS scores
FROM inference_data;
```

Look for `Tensor Engine:` and the operators beneath it. A single graph
can contain both the product and the addition. Read the plan alongside
[the execution diagram](architecture.md) before interpreting timings. This excerpt shows the relevant lines.

```text
│  Tensor Engine: arrayMap(…)
│    matmul → add
└──ReadFromMergeTree (default.inference_data)
```

Read from the bottom up. ClickHouse reads the table and passes the column
to the graph. The operator list describes the request to the engine.
Plain `EXPLAIN` neither runs the graph nor reports final device placement.
Use [query counters](gpu.md#measure-a-query) to investigate an actual run.

Next, [turn scores into probabilities](graphs.md).
