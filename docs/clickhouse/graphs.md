# Run explicit graphs

Use the [feature table](storage.md) from the SQL example. This time
keep the matrix and bias in a table and return two results per row.

```mermaid
flowchart LR
    F["features"] --> M["matmul"]
    W["position 0<br/>weights"] --> M
    M --> A["add"]
    B["position 1<br/>bias"] --> A
    A --> S["softmax<br/>probabilities"]
    A --> K["top_k_indices<br/>winning class"]
```

## Bind the weights

The experimental `tensorGraphEvaluate(graph, weights_table, inputs...)`
takes a constant [graph expression](../../tensor-engine-ir/docs/graph-language.md)
and a table name. Number each `shared` input from zero in declaration
order. The six numbers at position 0 fill the three rows of the matrix
in order. Position 1 supplies the bias. Pass `per_row` inputs as SQL
arguments in their own declaration order.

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

For the first row, scores `[6,5]` give the first class the larger
probability. Both outputs read the same scores. No second matrix
product is needed.

## Filter and group predictions

For a standalone version of the opening example, supply three observations
inline. ClickHouse filters by time and groups the winning classes. The
graph uses the same `classifier` table. Skip softmax when you only need
the index of the largest score.

```sql
WITH
    '(graph
       (shared w Float32 (3 2))
       (shared b Float32 (2))
       (per_row x Float32)
       (output (top_k_indices (add (matmul x w) b) 1)))' AS model
SELECT region,
       tensorGraphEvaluate(model, 'classifier',
                           features::FixedArray(3, Float32)).1[1] AS class,
       count() AS observations
FROM values('region String, hour UInt8, features Array(Float32)',
            ('west', 8, [1, 5, 0]),
            ('west', 9, [1, 2, 3]),
            ('west', 10, [2, 2, 3]))
WHERE hour >= 9
GROUP BY region, class
ORDER BY region, class;
```

Expect one group, `west`, class 0, with two observations. The 8 o'clock
row would have produced class 1.

## How rows are batched

For a graph without a loop, ClickHouse groups consecutive rows with
matching input shapes, resolves the outputs and calls `te_model_execute`
for each group. Non-null numbers, arrays and fixed arrays can supply
inputs. Q8_0 weights must be shared. A variable-length result such as
a loop history uses an Array for the variable dimension.

The server setting `tensor_weight_cache_size` bounds the weight cache.
Zero disables it. When the table changes, subsequent queries reload
the weights. An in-flight query sees the weights from its analysis.
GPU-resident copies have separate [memory counters](gpu.md#measure-a-query).

## Run a loop

A graph can contain a [loop](../../tensor-engine-ir/docs/graph-language.md#loops).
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

The matrix doubles each component. `next` supplies the next state and
`collect` appends a value to the history. The loop adapter calls
`te_model_run` once per SQL row because the step counts can differ.
Cancellation is checked between steps.

Eligible `arrayFold` expressions with a tuple accumulator can also become
a graph loop. By contrast, a recursive SQL CTE that invokes a graph per
step returns the state to a column at each iteration. The distinction
matters for [Granite generation](applications.md#run-granite).
