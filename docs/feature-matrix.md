# Backend feature matrix

Choose a row for the **execution path** you need. A backend can run a
graph without accelerating every operation in it. For example, all four
can express a rank-one state update. CUDA, Metal and ROCm can fuse
the recurrence in a resident graph or run it through a standalone API.

| Status | Meaning |
| --- | --- |
| **HW** | At least one representative case ran on physical hardware. |
| **Sim** | A representative case ran in PantheonSim. Physical hardware remains unverified. |
| **Code** | An implementation exists. This table makes no execution claim. |
| **No** | This specific path is unavailable. The original graph or a host implementation may still work. |
| **N/A** | A device-specific operation has no CPU counterpart. |

Hardware coverage includes x86-64 and ARM64 CPUs, NVIDIA RTX 4070 Ti SUPER
and Apple M4 Pro. CUDA entries refer to the full backend unless marked
Pascal. On the GeForce MX250, explicitly select `PascalDevice` in Rust
and call `require_device()` on the prepared plan to reject CPU fallback.

ROCm is experimental. The AMD simulator covers MI300X
and RX 6900 XT profiles with rocBLAS disabled. **No ROCm result here
establishes physical GPU performance or correctness.**

## Computation and precision

| Feature | CPU | CUDA | Metal | ROCm | Scope |
| --- | --- | --- | --- | --- | --- |
| Pascal Float32 kernels | N/A | HW | No | No | MX250 and RTX 4070 Ti SUPER. Equal-shape Add, rank-two MatMul with shared right operand, Slice, Transpose and reductions. The direct API also supports ID compaction and one selected matrix per vector. |
| Float32 graph execution | HW | HW | HW | Sim | Dense arithmetic, products and reductions |
| Sparse CSR and COO products | HW | HW | HW | Code | [Direct Rust API](../tensor-engine-core/docs/tensor-semantics.md#sparse-left-operands). Convert COO once to CSR, then multiply by dense Float32. GPU operands and results can stay resident. |
| Float64 matrix products | HW | HW | HW | Sim | Metal uses software arithmetic |
| Float64 softmax and top-k | HW | HW | No | Code | Metal host graphs can fall back to CPU |
| Widened integer arithmetic | HW | HW | HW | Sim | Same-type add, multiply, sum and matrix products |
| Large Float32 top-k | HW | HW | HW | Code | Includes lines longer than 2,048 with k above 64 |
| Float32 products with Int8 or Q8_0 weights | HW | HW | HW | Sim | Direct products |
| Grouped Q8_0 × Q8_1 pipeline | N/A | HW | No | Sim | Grouped bank API, distinct from model-specific expert kernels |
| ALP and T64 decode | HW | HW | HW | Sim | Separate column APIs |
| Direct compressed block summaries | HW | HW | HW | Code | Check type and precision limits before aggregation |

See [direct products](backends.md#direct-matrix-products) and
[graph placement by type](backends.md#verified-graph-placement) for
layout restrictions and the exact conversion pairs. A view can have
no compute step. A CPU fallback never counts as GPU support here.

## Graph transformations and fusion

| Feature | CPU | CUDA | Metal | ROCm | Scope |
| --- | --- | --- | --- | --- | --- |
| Eliminate redundant graph operations | HW | HW | HW | Code | Call `ResolvedGraph::optimized()` once per input signature to share identical expressions and simplify transposes, slices and reshapes. |
| Shared-input matrix rewrite | HW | Code | Code | Code | Explicit `ResolvedGraph::shared_input_products` for plain Float32 matrices |
| Qwen4 resident shared projections | N/A | HW | HW | Code | Float32 weight banks for hyper-connection, recurrent, key/value and shared expert products. Check `DeviceStats::products_saved` for actual selection. |
| Dynamic index plan reuse | N/A | HW | HW | Code | [ResidentPipeline](../tensor-engine-runtime/docs/memory-management.md#reuse-plans-with-dynamic-indices) rebinds current buffers. Shape inference and structural plans have separate hit counters. |
| Qwen4 device-resident prefill routing | N/A | HW | HW | Code | Grouped Float32 gate/up and down products use GPU TopK indices. Streamed decode can still download file selectors. |
| Independent projection batching | Code | HW | HW | Code | Explicit `ResolvedGraph::auto_batch` rewrite |
| Loop projection batching | Code | HW | HW | Code | `batch_loop` on eligible bounded loops |
| Fetch selected weight blocks from storage | HW | HW | HW | Code | Host-side `WeightBlocks::select` compacts immutable axis-zero slices and remaps host IDs before upload. Separate staging and cache budgets. |
| Resident index compaction for storage | N/A | HW | HW | No | [WeightBlocks::select_resident](../tensor-engine-runtime/docs/memory-management.md#select-from-resident-indices) reads back a count and distinct UInt32 IDs. Ranks stay on device. |
| Scatter and scatter-add | HW | HW | HW | Code | Float32 slices, one UInt32 index vector per row or shared. Invalid destinations are skipped. Repeated indices use the last update or add in input order. |
| Convolution | HW | HW | HW | Code | Float32 conv2d on contiguous CHW or NCHW inputs with OIHW filters. Supports asymmetric padding, strides, dilation and groups including depthwise filters. |
| Native Float16 and BFloat16 computation | No | HW | HW | No | [Resident Rust API](../tensor-engine-core/docs/tensor-semantics.md#direct-16-bit-arithmetic) for Add, Sub, Mul and MatMul. CPU supplies a software reference. BFloat16 needs SM80 or Metal 3.1 with device support. |
| Float16 and BFloat16 storage | HW | HW | HW | Code | Graph MatMul on either side, mixed inputs, Float32 accumulation and output. Use dequantize for other consumers. CUDA standalone DeviceMatrix excludes these encodings. |
| Cached BF16 matrix products | N/A | HW | HW | Sim | Separate `Device::with_bf16_cache` budget and Float32 accumulation |
| Immutable weight block cache | N/A | HW | HW | No | [Bounded](../tensor-engine-runtime/docs/memory-management.md#cache-immutable-blocks-on-device) slots per source and device. Only misses upload weights. Includes Pascal on MX250. |
| Pipelined weight selection | N/A | HW | HW | No | [One request ahead](../tensor-engine-runtime/docs/memory-management.md#pipeline-weight-requests) on a local reader thread during consumption. Includes Pascal on MX250. One shared bank, ordered writes. |
| Partition oversized selections | N/A | HW | HW | No | [WeightBlocks::partition_resident](../tensor-engine-runtime/docs/memory-management.md#partition-oversized-selections) packs fixed-width rows by resident rank and scatters results to the original positions. Includes Pascal on MX250. |
| Storage, host and GPU traffic planning | N/A | HW | HW | No | [DeviceWeightBlocks::execute_traffic](../tensor-engine-runtime/docs/memory-management.md#choose-a-weight-traffic-policy) chooses full, selected, regenerated or retained weights using local costs. Includes Pascal on MX250. |
| Group rows by device-resident indices | N/A | HW | HW | Code | Float32 row vectors times a shared matrix bank selected by UInt32 IDs. Preserves choice order and repeated IDs. CUDA reuses each input across four columns for aligned banks and outputs when the width is at least 64 and divisible by four. |
| Gathered matrix bank times column vectors | N/A | HW | HW | Sim | Expressions, axis-zero UInt32 indices with shared or per-index Float32 vectors |
| Direct PTX expression specialization | N/A | HW | No | No | [Opt in](../tensor-engine-cuda/README.md#specialize-repeated-expressions) on full CUDA for maps, checked stencils and thread or warp sums. Per-device cache, no NVRTC. |
| Cross-submission fusion | HW | HW | HW | Code | [Compose linked graphs before dispatch](../tensor-engine-runtime/docs/memory-management.md#joining-graph-submissions). CPU loop state and observations, CUDA Qwen4 and paired loop steps, Metal pointwise pair. |
| Elementwise expression fusion | N/A | HW | HW | Sim | GPU `Expressions` provider |
| MatMul with bias and activation | N/A | HW | HW | Code | GPU expression epilogue for eligible projections |
| UInt8 conversion inside MatMul | N/A | HW | HW | Code | Convert to Float32 while reading the left operand |
| Elementwise fusion across ReduceSum | N/A | HW | HW | Code | Float32, one consumer expression with one output element per sum. Full CUDA also runs short gated dot products, optional residual additions and scaled sums of gated values in registers for one logical row and fewer than 32 terms. Other programs keep the general path. |
| Wide RMS normalization | N/A | HW | HW | Sim | Single-dispatch Float32 expression, last axis wider than 256 |
| Packed row concatenation | N/A | HW | No | Code | `PackRows` for separate input allocations |
| Int8 dequantization inside MatMul | N/A | HW | No | Code | Graph conversion folded into a product |
| Strided view consumers | N/A | HW | HW | Code | Float32 unary and binary maps can read permutations and fixed-start slices directly, including broadcast operands. |
| Strided view reductions | N/A | HW | HW | No | [Float32 sum, maximum, minimum and product](../tensor-engine-runtime/docs/memory-management.md#reduce-a-view) on fixed-start slices and permutations. Includes Pascal via PascalExpressions. |
| Transpose and MatMul fusion | N/A | HW | HW | Sim | Float32, swap the final two axes of either or both operands |
| Flat gather and map fusion | N/A | HW | HW | Sim | One logical row, full-length single-use Float32 gathers with checked UInt32 indices |
| Multi-row stencil fusion | N/A | HW | HW | Code | Row-local indices, shared or per-row fields and maps. CUDA also supports direct PTX specialization. |
| Explicit rank-one scan | N/A | HW | HW | Sim | Float32, 1–128 state rows, one kernel returning state and projections. CUDA tiles 128-row states with a multiple of eight columns. |
| Automatic rank-one scan | N/A | HW | HW | Sim | Single logical row, Float32, 1–128 state rows, final state exported. Uses the same CUDA tiles as explicit scans. |

To enable cached weights, call `device.with_bf16_cache(bytes)?` before
creating the pipeline and deduct those bytes from its memory budget.
The cache keeps the original Float32 matrix available for fallback.
Metal (Apple7 or newer) retains Float32 activations. CUDA (SM80 or
newer with cuBLAS) and ROCm round activations to BF16 for packed
matrix products and retain Float32 for matrix-vector products. These
choices can affect rounding and predictions.

Rewriting a graph and submitting it are separate operations. A
`ResidentPipeline` submission does not automatically invoke every
rewrite or expression provider. For an ordered rank-one update,
compare `ResidentPipeline::scan_dispatches()` before and after submission.

When the inputs are already resident, call the backend's
`Device::enqueue_rank_one_scan` directly. Use dense row-major Float32
buffers on the same stream. For `T` ordered steps and `B` independent
sequences, supply the initial state `[B,R,C]`, key and query `[T,B,R]`,
target `[T,B,C]`, and decay and gain `[T,B]`. All dimensions must be
positive. A step first scales the state by decay, then adds the outer
product of the key and the gain-scaled prediction error.

```rust,ignore
let (next_state, projections) = device.enqueue_rank_one_scan(RankOneScan {
    shape: [steps, batch, rows, columns],
    initial: &state,
    key: &key,
    target: &target,
    query: &query,
    decay: &decay,
    gain: &gain,
})?;
```

For both scan APIs, CUDA reads and writes adjacent columns together when
`R = 128` and `C` is divisible by eight. The kernel uses shared memory to
redistribute the columns without changing the state layout or the order
of the updates. Other supported shapes keep the general scan path.

Pass `next_state` directly into a subsequent scan. The second buffer holds
the projection of the updated state onto the query at every step, in
`[T,B,C]` order. Wait for completion before reading results on the host.

For a stencil such as `x[west[i]] + x[east[i]] - 2*x[i]`, use two
axis-zero gathers over a flat vector and enable the GPU expression
provider. Look for `GatherExpression` in the session profile. Returning
a gathered vector as an additional output keeps that gather separate.
For a batch of grids, flatten each grid separately. A row containing
`H × W` cells uses indices from zero through `H × W - 1`, even when the
device allocation holds several rows. Do not add a batch offset. Declare
each neighbor map `shared` for a common boundary rule or `per_row` for
independent maps. The field can also be shared. The result is stored
separately so every neighbor reads the original field.

```text
(graph (per_row x Float32) (shared west UInt32) (per_row east UInt32)
  (output (add (mul x -2.0)
               (add (gather x west 0) (gather x east 0)))))
```

The source, each map and the output must cover the same number of cells
per grid. An invalid neighbor reports `IndexOutOfRange`. On CUDA and
ROCm, `Expressions::with_stencil(false)` disables this optimization
while retaining pointwise fusion.

For wide RMS normalization, the expression provider recognizes
`(x * reciprocal(sqrt(reduce_sum(x*x) * scale + epsilon))) * weight`
along the last axis. Supply a weight vector or a tensor matching the input.
Look for `RmsNorm` in the profile. Shorter vectors keep the ordinary
expression path. CUDA and ROCm expose `Expressions::with_rms_norm(false)`
to disable this fusion independently.

## Resident execution and memory

The Rust planner can assign work to multiple GPUs on one machine. The
two-GPU placement and reservation test uses simulated devices. Simultaneous
execution on two physical GPUs in one machine remains unverified.
The [ClickHouse CUDA integration](clickhouse/gpu.md) selects local device 0.

| Feature | CPU | CUDA | Metal | ROCm | Scope |
| --- | --- | --- | --- | --- | --- |
| Measured placement and reservations | HW | HW | HW | Code | In-process planner for contiguous fragments and atomic pool reservations. The host supplies timings and device availability. |
| Partition and exchange planning | HW | HW | HW | Code | Row and K splits with ordered merging. Hardware coverage is for Float32 MatMul fragments. Halo tests use logical CPU workers. |
| Ordered streaming tasks | HW | HW | HW | Code | Host-managed backpressure and restart from an atomic sink cursor. Float32 MatMul verified on Metal and both CUDA paths, including Pascal. |
| Resource graph | HW | HW | HW | Code | Host-supplied pools, directed routes and capability queries. ROCm topology tested only with synthetic data. |
| ResidentPipeline expression fusion | N/A | HW | HW | Sim | Opt in with `ResidentPipeline::with_fusion()` before submitting graphs |
| Ordered resident graph repetition | N/A | HW | HW | Code | `ResidentPipeline::repeat` carries fixed-shape state, samples observations and supports early termination. ROCm waits between graphs. |
| Shared-input matrix selection | N/A | HW | HW | Code | `with_batch_stages()` compares packing and slice traffic for both operand orders. CUDA also prices additional launches by default. |
| Lifetime-based resident batching | N/A | HW | HW | Code | `with_batch_stages()` for independent Float32 projections and fixed loops. Shape-specific programs share the pipeline capacity. |
| Resident plan reuse | N/A | HW | HW | Sim | Same graph and compatible input metadata |
| Shared allocation accounting | N/A | HW | HW | Code | Views, weights and pending submissions |
| Contiguous slice views | N/A | HW | HW | Code | Reuse the backing allocation |
| Partial resident updates | N/A | HW | HW | Code | Preserve live aliases |
| Deferred waits across graphs | N/A | HW | HW | No | CUDA needs asynchronous allocation outside capture |
| Asynchronous observation points | N/A | HW | HW | No | [ResidentChain::observe](../tensor-engine-runtime/docs/memory-management.md#asynchronous-observation-points) checks one resident output before publishing speculative results. Full CUDA and Metal only. |
| Prefix completion under pressure | N/A | No | HW | No | Commit and wait only for earlier queued work |
| Bounded resident buffer pool | N/A | HW | HW | Sim | Runtime-controlled reuse with pool statistics, excluding driver caches |
| Binary operation during upload | N/A | HW | HW | Code | Reuse an upload slot with a resident operand |
| Input prefetch | N/A | HW | Code | Code | Metal can fill shared memory while earlier work runs |
| Output prefetch | N/A | HW | No | Code | Device-to-host staging before a CPU consumer |
| Metal dispatch plan and binding reuse | N/A | No | HW | No | Opt in with `Device::with_persistent_bindings()`. Dense Float32 elementwise kernels and fused expression programs reuse dispatch geometry, scalar parameters and idle buffer slots. Metal still encodes each dispatch. |
| Automatic CUDA graph regions | N/A | HW | No | No | Opt in with `Device::with_region_replay()`. Dense Float32 elementwise and compatible fused expressions can share a region. Replay orders idle buffers of equal size by allocation age and skips the node update pass when all arguments match. See `Device::binding_stats()`. |
| Fixed-shape graph capture and replay | N/A | HW | No | Sim | `GraphPipeline` with compatible bindings |

A cached plan does not imply captured GPU commands or reused physical
storage. See [memory management](../tensor-engine-runtime/docs/memory-management.md)
for ownership, eviction and budget rules.

## Tiled products

| Feature | CPU | CUDA | Metal | ROCm | Scope |
| --- | --- | --- | --- | --- | --- |
| Integer K panels | HW | HW | HW | Code | Widened partial products before final saturation |
| Device Float32 accumulation | N/A | HW | HW | Code | Accumulate K panels without a host merge. Metal uses MPS or its small-product kernels. |
| Device Float64 accumulation | N/A | HW | HW | Code | Keep binary64 partials on device. Metal uses software double arithmetic. |
| Device quantized accumulation | N/A | HW | HW | Code | Int8 or Q8_0 panels into Float32 |
| Double-buffered K transfers | N/A | HW | No | Code | Dense Float32 with BLAS available |
| Pipelined matrix tiles | N/A | HW | No | Code | Overlap tile transfer and product execution |

A missing device accumulator can still allow tiled execution with a host
merge. For a specific graph, [inspect placement](backends.md#check-placement-before-execution)
and use `require_device()` to reject fallback on the supported session path.


## Interfaces and inference

| Feature | CPU | CUDA | Metal | ROCm | Scope |
| --- | --- | --- | --- | --- | --- |
| C graph execution | HW | HW | HW | Sim | [C API](../tensor-engine/docs/c-api.md#select-a-gpu) |
| Concurrent C host graph execution | N/A | HW | No | No | CUDA device selection uses two engine-owned streams, FIFO admission and one-shot cancellation. Shared weight publication and worker completion fence access across streams. |
| Shared C graph weights across streams | N/A | HW | No | No | Keyed immutable inputs use one allocation in the selected CUDA context. The queue accounts for persistent weights and execution reservations. |
| Calibrated C host graph placement | N/A | HW | No | No | CUDA host graphs with shared inputs can use the common Cost Model and placement planner. Supply a machine-specific table through `TE_C_ABI_COSTS`. |
| Calibrated C host graph strategies | N/A | HW | No | No | CUDA host calls can choose whole operations, output tiles or contraction panels together with expression fusion and region replay. Profiles match the resolved graph, rows, worker budget and shared-input residency. |
| Host-output numerical policies | HW | HW | Code | Code | Rust host-output plans can use the same-host CPU reference or validate against an absolute/relative bound. The CUDA C ABI queue also accepts a numerical policy. |
| Granite inference | HW | HW | HW | Sim | ROCm uses the portable device session |
| Granite continuous batching through C | No | HW | No | No | The separate LLM C ABI exposes iteration-level batching and paged KV for local Granite Q8_0 inference. Verified mixed prompts, ordered output, cancellation and page reuse against the direct Rust batch on CUDA. |
| Qwen4 inference | HW | HW | HW | Sim | Tiny and Wide fixtures on CUDA, Metal and simulated ROCm |
| Full-model packed Qwen4 streaming | HW | HW | Code | Code | Full Qwen4-35B-A3B text trunk on black from local GGUF ranges larger than host RAM and VRAM. Benchmarked with a short context and cooperative cancellation. |
| Shared host weight cache across models and queries | HW | HW | Code | Code | Qwen4 uses private caches by default. Sessions can opt into one bounded decoded-weight cache, reclaim unused model shares and coalesce concurrent reads for one immutable weight range. CUDA verification covers shared host weights. |

Model support does not imply that the model uses every optimization
available on its backend. See the [LLM guide](../tensor-engine-llm/README.md)
for the separate inference APIs.
