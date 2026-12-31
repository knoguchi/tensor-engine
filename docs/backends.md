# Choosing a backend

Choose the execution API first. A device can support more operand types for
a single matrix product than for a graph.
See [four-backend measurements](validation.md) for examples where a CPU
call finishes sooner, even when every step can run on the GPU.

| Task | Entry point | What stays on the GPU |
| --- | --- | --- |
| Run a CPU graph | `execute` | Nothing |
| Run consecutive operations on one GPU | `execute_on` | Live tensors within this call, subject to the byte budget |
| Reuse immutable graph weights | [`DeviceSession::execute`](../tensor-engine-runtime/docs/memory-management.md#keep-weights-across-calls) | Keyed shared inputs that fit alongside the working set |
| Accelerate selected matrix products | `execute_with` and CUDA or ROCm `CachedDevice` | Eligible constant matrices across calls, subject to cache eviction |
| Reuse one matrix directly | CUDA, ROCm or Metal `Device::upload` and `Device::matmul` | The uploaded matrix until you drop it |
| Decode [column codecs](../tensor-engine-core/docs/tensor-semantics.md#column-codecs) | CPU `codec::decode`, CUDA or ROCm `Decoder` or Metal `Device::decode` | The decoded column, in memory of the caller |

## Direct matrix products

| Left operand | Right operand | Result | [CPU](../tensor-engine-cpu/README.md) | [CUDA](../tensor-engine-cuda/README.md) (Linux, NVIDIA) | [Metal](../tensor-engine-metal/README.md) (macOS) | [ROCm](../tensor-engine-rocm/README.md) (Linux, AMD) |
|---|---|---|:---:|:---:|:---:|:---:|
| `Float32` | `Float32` | `Float32` | yes | yes | yes | yes |
| `Float32` | `Int8` | `Float32` | yes | yes | yes | yes |
| `Float32` | `Float32` as `Q8_0` | `Float32` | yes | yes | yes | yes |
| `Float64` | `Float64` | `Float64` | yes | yes | software | yes |
| Any integer | Same integer | Same integer | yes | yes | yes | yes |

The direct API reuses the graph integer kernel with a 192-bit accumulator
and saturates once at the end. A shared left input repeats across logical
rows. CUDA and Metal matched CPU products for all eight integer types with
shared and per-row left inputs, including saturation. Metal Float64 products
use the same software multiply-add in direct and graph calls.

| Backend | Operating systems | Hardware | Tested on |
|---|---|---|---|
| CPU | Linux, macOS | x86-64 (AVX2, AVX-512, AVX-VNNI) and ARM64 (NEON), others portable | Linux x86-64 and ARM64 in CI, macOS locally |
| CUDA | Linux | NVIDIA GPU with a driver that provides `libcuda`; compile kernels with nvcc | Linux x86-64, GeForce RTX 4070 Ti SUPER |
| ROCm **(experimental)** | Linux | AMD GPU with HIP, optional rocBLAS | PantheonSim only (MI300X and RX 6900 XT). Never tested on a physical AMD GPU. |
| Metal | macOS | GPU with Metal support | Apple M4 Pro |

## Graph execution

[ROCm](../tensor-engine-rocm/README.md#graphs) uses the same graph
dispatch as CUDA, including strided and quantized operations, expression
fusion and selected products. The measured CUDA results below apply to
NVIDIA hardware. See the [ROCm test instructions](../tensor-engine-rocm/README.md#validation)
for the AMD hardware tests.

CPU, CUDA and Metal graphs support same-type integer `add`, `mul`,
`reduce_sum` and dense `matmul` with [widened intermediates](../tensor-engine-core/docs/tensor-semantics.md#arithmetic-precision).
See [verified graph placement](#verified-graph-placement) for the operator
matrix and the exceptions for Float64 on Metal.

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

### Check placement before execution

Use a fresh `DeviceSession` with the desired fusion provider. Call
`prepare_backend(graph, inputs, rows, budget)` with resolved input
descriptors, constant flags and row counts. Payloads can be empty.
The returned plan holds the session until dropped. Inspect `steps()`
for operation names, types, fusion and per-step copies. `resources()`
includes final output downloads and peak device working bytes.

- `fallback == None` selects a GPU kernel.
- `Fallback::Unsupported` means the backend lacks a kernel for the
  resolved types, shape or layout.
- `Fallback::Budget` means the operation cannot fit even after eviction.

`require_device()` identifies the first CPU operation. Pass `true` to
`plan.execute(inputs, outputs, true)` to enforce this check before any
work. The plan accepts new data with matching metadata. Host I/O, spills
and views are allowed. A successful check cannot guarantee a future
allocation or validate data-dependent indices.

This path uses serial, unkeyed host batches with capacity-based placement.
A cached, calibrated, tiled or reordered session can make different
decisions. See the [C interface](../tensor-engine/docs/c-api.md#inspect-and-require-gpu-execution)
and [hardware results](validation.md#backend-preflight).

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
CUDA and Metal run UInt32 `contains` and Q8_0 `gather` and `dequantize`.
The gather copies complete encoded columns or matrices. Dequantization
reads the block scales and writes row-major Float32 values.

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

Metal moves Float64 elements as 64-bit words, preserving their bits.
For Float64, Metal implements `add`, `sub`, `mul`, sum, product, minimum
and maximum reductions, and matrix products using integer arithmetic.
The [M4 Pro results](validation.md#software-float64-on-metal) show the
cost of software arithmetic and when it avoids host transfers.
Other Float64 arithmetic and conversions between Float64 and other
types run on CPU.
`(matmul x (dequantize w))` converts the whole matrix first.

On an M4 Pro, `device.automatic_session()` selects CPU or Metal for
each calibrated Float64 step of a host graph. This can avoid a round
trip for an isolated operation and keep a long chain on Metal. See
[measured placements](validation.md#automatic-float64-placement).
`DeviceSession::new` and C backend inspection retain the capacity policy.

### Transpose on Metal

A standalone transpose can use 32 × 32 tiles when the input and output
have different contiguous axes and both extents reach 32 after merging
adjacent dimensions. Threads load contiguous input rows into padded
threadgroup memory and write contiguous output rows. The shader moves
integer words of the original width, including the exact bits of floating
values. Other layouts keep the general strided path. See the
[M4 Pro timings](validation.md#metal-transpose).

### Transposed products on Metal

With graph fusion enabled, `(matmul x (transpose w 1 0))` reads a
Float32 weight matrix stored as N × K directly. The same rule applies
to the left operand and to both operands together. For higher ranks,
swap only the last two axes. Other axes keep their batch order. A
transpose requested as a graph output stays materialized. The planner
also checks storage owners and available device memory.

MPS accepts the original matrices with transpose flags. Small products
can index the physical layout directly. For a batch of transposed left
matrices with a broadcast right operand, compatible Apple GPUs can run
one SIMD-group matrix kernel across the batch. See the
[M4 Pro results](validation.md#fusing-transpose-with-matmul-on-metal)
for memory savings and latency regressions.

### Expressions on Metal

Metal and CUDA share [fusion selection](../tensor-engine-runtime/src/expression.rs).
The planner follows views and checks shapes, consumers and output ownership.
Each elementwise part can read eight leaves and execute up to 32 instructions.
Concatenations can produce several disjoint dispatches. Metal generates a
shader for each selected part, with fast math disabled. A fused sum walks
its reduction axis in one thread per output. Long reductions can benefit
from the separate parallel reduction kernel.

Small Float32 products can absorb a shared column bias and sigmoid, SiLU
or square. Small UInt8 inputs can convert to Float32 within the product.
The automatic shape rules come from the CUDA implementation. The planner
can decline a replacement under memory pressure or when an intermediate
has an external reader.

C graph calls with shared inputs enable fusion automatically. Set
`TE_METAL_TRACE=1` before selecting the device to print per-model call
and dispatch counts to standard error on model release. Rust users can
[register the fusion cache](../tensor-engine-metal/README.md#graph-fusion).
See the [M4 Pro measurements](validation.md#metal-fusion-on-the-m4-pro).

## Verified graph placement

The [graph language](../tensor-engine-ir/docs/graph-language.md#element-types)
defines valid operand types. A rejected combination such as integer
`exp` needs an explicit conversion before execution. The following
placements apply to materialized dense steps with enough memory.

| Graph operation | Types | CPU | CUDA | Metal |
| --- | --- | --- | --- | --- |
| `reshape` | All ten plain types | View | View | View |
| `slice`, `transpose`, `concat`, `gather` | All ten plain types | CPU | GPU | GPU |
| `convert` | All 100 ordered pairs | CPU | GPU | GPU for 82 pairs, CPU for 18 involving a change to or from Float64 |
| `add`, `mul`, `reduce_sum`, `matmul` | Same type, all ten | CPU | GPU | GPU |
| `sub` | Float32, Float64 | CPU | CPU | GPU for Float64, CPU for Float32 |
| `reduce_min`, `reduce_max`, `reduce_prod` | Float32, Float64 | CPU | GPU | GPU |
| Other arithmetic, comparisons, `keep`, cumulative operators, softmax, top-k | Float32, Float64 | CPU | GPU | GPU except Float64 |
| `contains` | UInt32 set and queries | CPU | GPU | GPU |
| `gather` | Q8_0 with UInt32 indices | CPU | GPU | GPU |
| `dequantize` | Int8 or Q8_0 to Float32 | CPU | GPU | GPU |
| `matmul` | Float32 with a shared Int8 or Q8_0 matrix | CPU | GPU | GPU |

**Large top-k.** For dense lines longer than 2,048 with `k > 64`,
both backends sort tiles of 256 elements and merge pairs of sorted runs
on the GPU. Each run keeps at most `k` original indices. Each output
rank finds its position by binary search. The last merge writes values
or indices directly. Equal values favor earlier positions and NaNs come
last. CUDA compares Float64 inputs at full precision.

For a line of length `n`, the two temporary index buffers together cost
`8 × min(n, ceil(n / 256) × k)` bytes per line. The device session includes
this space in the placement budget. The separate CUDA GraphPipeline
capture path only accepts operations with zero workspace.
See the [boundary tests](validation.md#large-top-k).

**CPU fallback.** Metal uses the CPU for Float64 top-k, including
UInt32 index outputs. A byte budget too small for the operation, an unsupported
stride or offset, or a shape beyond kernel indexing limits can move
other steps to CPU. For example, `contains` and `gather` require zero
input offsets. A view has no compute step. ALP and T64 have separate column APIs on CPU,
CUDA and Metal. See [Metal column validation](validation.md#metal-column-codecs)
for dispatch counts and precision.

**Test results.** The 238 cases on [CUDA](../benchmarks/performance/cross-platform/placement-184.csv)
and [Metal](../benchmarks/performance/cross-platform/placement-metal-186.csv)
use two logical rows and a 16 MiB budget. Each graph runs first with
`execute`, then with a profiled `DeviceSession` without optional fusion.
The test requires exactly one recorded step on the expected device and
zero CPU co-execution rows, or no step for a reshape. It compares copies,
integers, top-k results and encoded blocks exactly. The floating error limit is
`tolerance × (1 + abs(reference))`, with 1e-5 for Float32 and 1e-12 for
Float64. All cases matched. Results describe these shapes, not a guarantee
for every layout.

| Host | GPU steps | CPU steps | Views |
| --- | ---: | ---: | ---: |
| black, RTX 4070 Ti SUPER | 228 | 0 | 10 |
| Apple M4 Pro | 193 | 35 | 10 |

Run the corresponding command on each host to print placement per graph.

```sh
cargo test --release --locked -p tensor-engine-cuda --test types operator_coverage -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test types operator_coverage -- --nocapture
```

## C and C++ callers

Build `tensor-engine` with `--features metal` on macOS or `--features cuda` on Linux.
The [C API](../tensor-engine/docs/c-api.md#select-a-gpu) runs whole models on
the device, and can [keep results there](../tensor-engine/docs/c-api.md#keep-results-between-calls)
between calls. See the [C simulation results](validation.md#c-simulation-results)
for time and peak working memory. CUDA streams and raw device pointers
require the CUDA build.

## Check a device

The [hardware test](../tensor-engine/tests/gpu_graph.rs) compares results
with the CPU and counts transfers. Run the command for your platform.

```bash
# Linux with CUDA
cargo test --locked -p tensor-engine --features cuda --test gpu_graph -- --ignored

# macOS with Metal
cargo test --locked -p tensor-engine --test gpu_graph
```

## Simulated GPU tests

The [GPU correctness workflow](../.github/workflows/pantheonsim.yml) runs
[PantheonSim v0.2.3](https://github.com/pantheongpu/pantheonsim/releases/tag/v0.2.3)
on Linux x86-64 CPU runners. Pull requests exercise T4, A100, H100, MI300X
and RX 6900 XT profiles. Scheduled and manual runs add RTX 3060 and L40S.

To reproduce a profile locally, unpack the Ubuntu 22.04 `cudanone` release.
It includes both `libcuda.so` and `libamdhip64.so`. Install nvcc for CUDA
or hipcc for ROCm. The [CI installer](../ci/install-pantheonsim.sh) lists
the exact toolkits and checksums.

```sh
bash ci/pantheonsim.sh /path/to/unpacked/simulator a100
bash ci/pantheonsim.sh /path/to/unpacked/simulator mi300x
```

The tests compare numerical results and check graph placement, transfers
and HIP graph replay. CUDA stream capture returns `CUDA_ERROR_NOT_SUPPORTED`
in this release, so CUDA runs ordinary graphs without capture. The simulator
runs PTX or HIP code objects on the CPU.
The AMD jobs disable rocBLAS to exercise our kernels. The RX 7900 XTX
profile is excluded because this release cannot execute
`v_cvt_u32_u16_e32`. Use physical hardware for performance, library
integration and asynchronous behavior.
