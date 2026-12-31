# Apply a graph to real data

## Filter a grid

Imagine a table with one row per observation time and region. ClickHouse
can select the latest grid in each region. A tensor expression can then
compute a local average at every interior cell. For a small reproducible
example, use two **synthetic** grids of pixel values.

```sql
SET allow_experimental_fixed_array_type = 1, fuse_tensor_functions = 1;

CREATE TABLE images
(
    region String,
    observed_at DateTime('UTC'),
    pixels FixedArray(4, 4, Float32)
)
ENGINE = MergeTree ORDER BY (region, observed_at);

INSERT INTO images VALUES
    ('west', '2025-04-30 23:02:00',
     [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]),
    ('west', '2025-05-01 00:02:00',
     [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]]);

SELECT region,
       einsum('ijkl,kl->ij',
              arraySlidingWindows(pixels, [3, 3]),
              [[1,1,1],[1,1,1],[1,1,1]]::FixedArray(3, 3, Float32)
       ) AS totals
FROM images
WHERE region = 'west'
ORDER BY observed_at DESC LIMIT 1;
```

Expect `west` and `[[54,63],[90,99]]`. The top-left window sums
`1+2+3+5+6+7+9+10+11`. Divide each total by nine for the local
mean. Use weights of one ninth in the kernel to do that directly.

```mermaid
flowchart TD
    G["Grid [4, 4]"] --> W["arraySlidingWindows<br/>[2, 2, 3, 3]"]
    W --> E["einsum<br/>sum over k and l"]
    K["Kernel [3, 3]"] --> E
    E --> O["Four window totals [2, 2]"]
```

The first two axes locate the window. The last two select cells inside
it. The windows move one cell at a time without padding. Place
`EXPLAIN` before the SELECT to inspect the translation. Overlapping
windows can duplicate values in intermediate tensors.

For tiled input, read a one-cell border around each tile and keep only
its interior.

The tested plan for the filter contained the following operations.

```text
gather × 2 → (reshape → transpose) × 2 → reshape → matmul → reshape
```

## Run Granite

For text generation, ClickHouse can tokenize the input, invoke a model
and turn token IDs back into text. The functions below come from the
[`tensor-run` companion project](https://github.com/knoguchi/clickhouse-llm/tree/tensor-run).
Follow its setup instructions to install the SQL functions and load
Granite 3.1 1B-A400M with `load-tensors --weights q8_0` under the name
`granite`. A fresh installation of the ClickHouse fork alone does not
provide these functions.

```sql
SELECT llm_detokenize(
    'granite',
    llm_generate_q8('granite',
                    llm_chat('granite', 'What is the capital of Japan?'),
                    32)
) AS answer;
```

Expect one text column. The exact answer depends on the loaded model.
This optional example follows the companion project and was not run in
the benchmark. Its [generation query](https://github.com/knoguchi/clickhouse-llm/blob/tensor-run/sql/tensor.sql)
uses a recursive CTE. Each iteration
passes the attention history (the KV cache) to the next step. The
weights can be shared, while each sequence needs its own history.
The [recorded ClickHouse trace](../../benchmarks/performance/clickhouse_llm/README.md)
shows how that choice affects transfers. Compare it with a
[loop inside the graph](graphs.md#run-a-loop).
