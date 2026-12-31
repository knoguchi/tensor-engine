# Choosing a backend

Choose the execution API first. A device can support more operand types for
a single matrix product than for a graph.

| Task | Entry point | What stays on the GPU |
| --- | --- | --- |
| Run a CPU graph | `execute` | Nothing |
| Run consecutive operations on one GPU | `execute_on` | Live tensors within this call, subject to the byte budget |
| Reuse immutable graph weights | [`DeviceSession::execute`](../tensor-engine-runtime/docs/memory-management.md#keep-weights-across-calls) | Keyed shared inputs that fit alongside the working set |
| Accelerate selected matrix products | `execute_with` and CUDA `CachedDevice` | Eligible constant matrices across calls, subject to cache eviction |
| Reuse one matrix directly | CUDA or Metal `Device::upload` and `Device::matmul` | The uploaded matrix until you drop it |
| Decode [column codecs](../tensor-engine-core/docs/tensor-semantics.md#column-codecs) | CPU `codec::decode` or CUDA `Decoder` | The decoded column, in memory of the caller |

## Direct matrix products

| Left operand | Right operand | Result | [CPU](../tensor-engine-cpu/README.md) | [CUDA](../tensor-engine-cuda/README.md) (Linux, NVIDIA) | [Metal](../tensor-engine-metal/README.md) (macOS) |
|---|---|---|:---:|:---:|:---:|
| `Float32` | `Float32` | `Float32` | yes | yes | yes |
| `Float32` | `Int8` | `Float32` | yes | yes | yes |
| `Float32` | `Float32` as `Q8_0` | `Float32` | yes | yes | yes |
| `Float64` | `Float64` | `Float64` | yes | yes | no |
| Any integer | Same integer | Same integer | yes | no | no |

| Backend | Operating systems | Hardware | Tested on |
|---|---|---|---|
| CPU | Linux, macOS | x86-64 (AVX2, AVX-512, AVX-VNNI) and ARM64 (NEON), others portable | Linux x86-64 and ARM64 in CI, macOS locally |
| CUDA | Linux | NVIDIA GPU with a driver that provides `libcuda`; compile kernels with nvcc | Linux x86-64, GeForce RTX 4070 Ti SUPER |
| Metal | macOS | GPU with Metal support | Apple M4 Pro |

## Graph execution

CPU, CUDA and Metal graphs support same-type integer `add`, `mul`,
`reduce_sum` and dense `matmul` with [widened intermediates](../tensor-engine-core/docs/tensor-semantics.md#arithmetic-precision).
Use graph execution for integer products on the GPU. Metal sessions
run Float64 operators on the CPU.

Start with the [Rust classifier](../tensor-engine-runtime/README.md#example).
Pass a mutable CUDA or Metal device and a byte budget to `execute_on`.
Both devices accept dense `Float32` scalar constants, vector or matrix
products with a constant right matrix, and the elementwise operators
`add`, `mul`, `exp`, `sqrt` and `reciprocal`. An elementwise input may
repeat a contiguous suffix of the output shape, such as a bias vector.

Both also have kernels for the other operators, on
[CUDA](#any-operator-on-cuda) and on [Metal](#any-operator-on-metal). For
example, the classifier keeps the scores on the GPU for the bias addition and
for softmax.

When memory runs low, the runtime can evict a live tensor and upload it
again on demand. If an operation cannot fit, the CPU runs it. A failed
transfer or kernel ends the call. See the [placement rules](../tensor-engine-runtime/docs/memory-management.md#placement-on-one-device)
for budget accounting and eviction order. The [CUDA benchmark](../benchmarks/cuda-budget/README.md)
measures the transfer cost of evicting a live tensor.

### Dense matrix products on CUDA

The [CUDA backend](../tensor-engine-cuda/README.md#dense-f32-products)
uses GEMV for a single F32 output row and cuBLAS SGEMM for eligible
multi-row products. The shape selects the implementation. For example,
the last-token vocabulary projection uses GEMV even during prefill.
See the [Granite comparison](../benchmarks/granite/README.md#dense-cuda-products)
for measured operation counts and throughput.

### UInt8 inputs on CUDA

With CUDA `Expressions` enabled, the following graph can load bytes
directly into a Float32 product.

```lisp
(graph (per_row x UInt8) (shared w Float32)
  (output (matmul (convert x Float32) w)))
```

Use a vector or matrix on the left and a shared plain K×N matrix on the
right. The conversion must feed only this product and cannot be an output.
The runtime can decline fusion for views or insufficient device memory.
There is no quantization scale. Every byte converts exactly to Float32.

The default uses a vector kernel for up to eight total matrix rows,
counting all logical rows. For larger inputs, explicit conversion keeps
the regular dense product available. To minimize tensor storage, request
`Expressions::new(&cones).with_epilogues(EpilogueMode::Fused)`. This
enables a tiled product that converts bytes while filling shared memory.
`EpilogueMode::Separate` keeps the conversion separate. Both overrides
also apply to bias and activation fusion. See the [measurements](../benchmarks/performance/README.md#uint8-inputs-on-cuda).

### MatMul epilogues on CUDA

CUDA `Expressions` recognizes `z = XW + b` followed by sigmoid, SiLU or
`z * z` using the existing graph operators. Sigmoid is expressed as
`reciprocal(1 + exp(-1 * z))` and SiLU as `z * sigmoid(z)`. Use a dense
Float32 vector or matrix for X, a shared K×N Float32 matrix for W and
a shared length-N Float32 vector for b. A product or biased value with
other readers stays available to those readers.

The default `EpilogueMode::Auto` fuses up to eight output rows across
the batch or an inner dimension K up to 64. Larger products otherwise
keep the ordinary product and expression kernels. Use
`Expressions::new(&cones).with_epilogues(EpilogueMode::Separate)` to
disable only product fusion or `EpilogueMode::Fused` to request it for
all supported shapes. Budget and host restrictions still apply. See the
[CUDA measurements](../benchmarks/performance/README.md#cuda-matmul-epilogues).

With [whole-graph calibration](../tensor-engine-runtime/docs/memory-management.md#cost-based-fusion),
the measured preference takes precedence over the epilogue mode. For a
projection output, the separate plan keeps bias and activation in a single
expression after MatMul. For an expression graph the separate plan disables
expression fusion. See the [comparison](../benchmarks/performance/README.md#cost-based-fusion).

With [per-region prices](../tensor-engine-runtime/docs/memory-management.md#per-region-fusion),
each projection can select its own epilogue even when another projection
shares its input. Separate projections retain the bias and activation
expression. For ordinary expressions a separate decision declines the
replacement at the specified root.

For repeated calls, use [automatic discovery and preparation](../tensor-engine-runtime/docs/memory-management.md#discover-and-reuse-fusion-candidates).
CUDA reports eligible expression, reduction and projection roots through
the installed `Expressions` backend. The prepared session retains their
compiled expression programs across calls with fresh buffers.

### Selected matrix products on CUDA

For a rank-three shared Float32 bank, CUDA can multiply a vector by each
matrix selected along axis zero. The supported layout has one logical row,
indices `[T, S]` of type `UInt32`, left input `[T, 1, 1, K]` or
`[T, S, 1, K]`, bank `[E, K, N]` and output `[T, S, 1, N]`. T × S must
fit in 65,535. Inputs must have zero offset. The gathered tensor must
only feed eligible products.

The kernel reads the selected weights directly. Budget for the **entire**
bank, left input, indices, output and a four-byte error flag. Invalid indices
fail the call. Unsupported layouts, Metal and insufficient budgets use the
CPU path. See the [Granite measurements](../benchmarks/granite/README.md#selected-expert-products).

### Any operator on CUDA

CUDA runs elementwise arithmetic, matrix products, reductions, cumulative
operations, softmax and top-k in `Float32` and `Float64`. Double products
use cuBLAS DGEMM when the layout permits it. Top-k compares the original
doubles and returns `UInt32` indices. Use `convert` to change precision.
Movement and conversion also support all integers.
The CPU handles `gather` and `dequantize` on Q8_0, `contains`, and
`top_k` when both k exceeds 64 and the last axis exceeds 2048.

Use `Float32` for products with `Int8` or Q8_0 matrices. A product with
an 8-bit matrix gives the same result as on the CPU up to the order in which
the CPU adds. `(matmul x (dequantize w))` with an `Int8` matrix has kernels of
its own, which convert the elements while they multiply. They read matrices that
`gather` selects from a shared `Int8` bank in place.

### Expressions on CUDA

Small operations take longer to launch than to compute. `Expressions` finds
chains of elementwise `Float32` operators in any graph and computes each result
element in one launch. It also takes in `convert` from `Int8` and `UInt8`.
It reads through `reshape`, `slice` and `transpose`, writes the
parts of nested `concat` in place, and takes in the operand of `reduce_sum`.
An operator joins a chain only if nothing else reads its result. Results are
the same as without fusion, except that sums over 32 elements or more can be
added in a different order. A single launch can process multiple logical rows,
including inputs that repeat across the batch. A split concat can require
one launch per part. The C API registers this optimization automatically.
Rust callers register it with `DeviceSession::set_fusion`. See the
[batch measurements](../benchmarks/performance/README.md#multi-row-expression-fusion).

### Granite CUDA fusion

The [LLM crate](../tensor-engine-llm/README.md#run-with-a-device-budget)
registers its own kernels for normalization, rotation, activation,
residual addition, [attention with a resident KV cache](../tensor-engine-llm/README.md#resident-kv-and-cuda-attention),
[routing and token selection](../tensor-engine-llm/README.md#cuda-routing-and-token-selection),
[grouped expert products](../tensor-engine-llm/README.md#grouped-expert-products)
and [expert weighting](../tensor-engine-llm/README.md#expert-weighting-and-residual-addition). The [runtime](../tensor-engine-runtime/docs/memory-management.md#register-fused-device-kernels)
checks replacement storage and schedules any remaining operations.
A fully resident Granite session can reuse a
[CUDA Graph for single-token decode](../tensor-engine-llm/README.md#cuda-graphs-for-decode).
The portable IR and serialized model stay unchanged.

## Any operator on Metal

Metal has the same kernels as [CUDA](#any-operator-on-cuda), with the same
limits, except those for `Float64`: the CPU runs all operations with it.
`(matmul x (dequantize w))` converts the whole matrix first, and expressions
are not fused.

## C and C++ callers

Build with `cargo build --release -p tensor-engine --features cuda` on Linux.
The [C API](../tensor-engine/docs/c-api.md#select-a-gpu) runs whole models on
the device, and can [keep results there](../tensor-engine/docs/c-api.md#keep-results-between-calls)
between calls. Use Rust for Metal.

## Check a device

The [hardware test](../tensor-engine/tests/gpu_graph.rs) compares results
with the CPU and counts transfers. Run the command for your platform.

```bash
# Linux with CUDA
cargo test --locked -p tensor-engine --features cuda --test gpu_graph -- --ignored

# macOS with Metal
cargo test --locked -p tensor-engine --test gpu_graph
```
