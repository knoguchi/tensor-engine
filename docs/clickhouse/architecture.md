# Follow a query from SQL to tensors

A SQL row is one example. A graph is the list of operations needed to
turn its input tensors into results. ClickHouse can pass many rows to
the same graph in a single call.

## Two ways to specify the computation

```mermaid
flowchart TD
    SQL["Array functions"] --> F{"Supported?"}
    F -->|Yes| G["Tensor graph"]
    F -->|No| C["ClickHouse functions"]
    T["tensorGraphEvaluate<br/>graph text and weights"] --> G
    G --> A["Adapter<br/>bind inputs and resolve shapes"]
    A --> P["Tensor Engine C API<br/>CPU or CUDA execution"]
    P --> R["ClickHouse result columns"]
    C --> R
```

**Start with SQL** when the computation fits array functions. The fork's
[expression translator](https://github.com/knoguchi/ClickHouse/blob/fixed-array-gpu/src/Interpreters/fuseTensorFunctions.cpp)
recognizes supported combinations, including some lambdas. With
`fuse_tensor_functions = 1`, a product followed by bias addition can
become a single graph. Turning the setting off separates functions.
Individual functions can still call Tensor Engine.

**Use an explicit graph** for a model with named intermediates, shared
weights, multiple outputs or a loop. The experimental
[`tensorGraphEvaluate` adapter](https://github.com/knoguchi/ClickHouse/blob/fixed-array-gpu/src/Functions/tensorGraphEvaluate.cpp)
takes the graph as a constant string. You control the operations and
their dependencies. The engine chooses how to execute them.

## Who owns each decision?

| Question | Owner |
| --- | --- |
| Which rows match, which table holds weights, how are results grouped? | ClickHouse |
| Can these SQL functions be translated together? | ClickHouse analyzer |
| How many rows have compatible shapes and where are the column buffers? | ClickHouse adapter |
| Are the tensor shapes compatible and what are the output sizes? | Tensor Engine resolves the descriptors supplied by the adapter |
| Which kernels can run together and which buffers can be reused? | Tensor Engine, within the chosen execution API |
| How are results ordered, persisted or returned to the client? | ClickHouse |

In the normal host path, [TensorGraph.cpp](https://github.com/knoguchi/ClickHouse/blob/fixed-array-gpu/src/Functions/TensorGraph.cpp)
passes batches to `te_model_execute`. Host columns can feed CUDA kernels.
A separate [GPU pipeline](gpu.md) can pass device buffers directly.
A single SQL graph need not correspond to one GPU kernel.

The [C API](../../tensor-engine/docs/c-api.md) describes the buffer and
lifetime contracts for adapter authors. SQL users can continue with
[the example table](storage.md).
