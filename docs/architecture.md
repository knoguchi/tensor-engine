# Architecture

Tensor Engine runs dense tensor computations over batches of rows. The calling
application chooses the batch size, allocates the input and output buffers,
and schedules each synchronous call. CPU kernels use one thread per call.
Operations can also [run on a GPU](backends.md).

## Choose an entry point

| Task | Rust | C or C++ |
| --- | --- | --- |
| Check a vector or matrix product | `tensor_engine_core::infer_matmul` | `te_matmul_resolve` |
| Multiply into a caller-owned buffer | `tensor_engine_cpu::matmul` | `te_matmul` |
| Prepare a graph | Parse a `Graph` or use `GraphBuilder` | `te_model_load` with shared weights |
| Determine output shapes | `Graph::resolve` | `te_model_resolve` |
| Evaluate a batch | `tensor_engine_runtime::execute` | `te_model_execute` |
| Keep results between calls, or run a loop | Not in the Rust API | `te_model_run` |
| Release a graph | Drop the Rust value | `te_model_release` |
| Decode a column | `tensor_engine_cpu::codec::decode` or the CUDA `Decoder` | `te_decode` or `te_decode_on_device` |

A direct product needs no graph. Use a graph for chained operations, shared
intermediate results, multiple outputs, or matrix products with leading dimensions.

## Follow a batch through the engine

Consider a classifier with two input rows. Each row has three features. Both
rows use the same weight matrix and bias.

```mermaid
flowchart TD
    features["features [3]"] --> matmul["matmul"]
    weights["weights [3, 2]"] --> matmul

    matmul --> add["add"]
    bias["bias [2]"] --> add

    add --> scores["scores [2]"]
    scores --> softmax["softmax"]
    scores --> topk["top_k_indices 1"]

    softmax --> out_prob["Float32 [2]"]
    topk --> out_idx["UInt32 [1]"]
```

1. **Describe one row.** The host declares `features` as a per-row input and
   `weights` and `bias` as shared. The graph has no database row count.
2. **Resolve shapes.** The IR checks types and determines the output descriptors.
   A fixed shape can be checked before any data is read. Unknown input shapes
   become concrete at resolution.
3. **Allocate outputs.** For two rows the host supplies 16 bytes for probabilities
   and 8 bytes for class indices. It can write directly into destination columns.
4. **Execute.** The runtime plans storage and evaluates required nodes in order.
   Both consumers read the same scores. Scratch storage becomes reusable after
   the last reader finishes.
5. **Consume or discard.** On success the host owns both complete outputs.
   On failure it discards both, even if some bytes were written.

The [runtime example](../tensor-engine-runtime/README.md#example) runs this
classifier. The [C example](../tensor-engine/README.md#example) returns just
the probabilities.

## Crate boundaries

| Crate | Responsibility | Direct workspace dependencies |
| --- | --- | --- |
| [core](../tensor-engine-core/docs/tensor-semantics.md) | Data layout, buffers, error codes, direct product validation | None |
| [ir](../tensor-engine-ir/docs/graph-language.md) | Graph syntax, types, dependencies, shape inference | core |
| [cpu](../tensor-engine-cpu/docs/cpu-execution.md) | Numeric kernels, CPU dispatch and column decoders | core |
| [runtime](../tensor-engine-runtime/docs/memory-management.md) | Input binding, storage planning, operator execution | core, ir, cpu |
| [cuda](../tensor-engine-cuda/README.md) | NVIDIA kernels, matrix cache and column decoder | core, ir, runtime on Linux |
| [rocm](../tensor-engine-rocm/README.md) | Experimental AMD GPU kernels | core, ir, runtime on Linux |
| [metal](../tensor-engine-metal/README.md) | Apple GPU kernels | core, runtime on macOS |
| [llm](../tensor-engine-llm/README.md) | Language model operations, graph construction and sequence state | core, ir, runtime, optional cuda or rocm on Linux or metal on macOS |
| [C ABI](../tensor-engine/docs/c-api.md) | Host pointers, model handles and status codes | core, ir, cpu, runtime, optional cuda or rocm on Linux or metal on macOS |

The IR has no dependency on a device or a database. The runtime calls CPU
kernels directly and accepts GPU implementations through its `Device` trait. The
C wrapper binds weights when loading a model. Rust callers supply all the inputs
on each execution.

## What survives a call?

The host can reuse a graph, immutable weights and compatible output allocations.
The runtime's scratch pool lasts for one execution. A C model borrows its weights
until release. It holds no generation history.

Token generation needs a KV cache that goes from step to step. There are two ways
to keep it:

- **Loop in the graph.** A [loop](../tensor-engine-ir/docs/graph-language.md#loops)
  runs all steps in one call of `te_model_run`. The cache is a state of the loop
  and can stay on the GPU when placement and memory allow.
- **Loop in the host.** Make the cache a graph input and the updated cache an
  output. The host decides whether to run another step and which cache to use.

See the [graph loop](clickhouse/graphs.md#run-a-loop) and the
[recursive SQL example](clickhouse/applications.md#run-granite).
