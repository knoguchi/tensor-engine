# C API

Use the static library `libtensor_engine.a` with the matching
`include/tensor_engine.h`. The header contains the exact declarations for
C and C++. Compare `te_abi_version()` with `TE_ABI_VERSION` before making
other calls. The library owns model handles. The caller owns tensor data.

## Multiply two tensors

Use `te_matmul_resolve` to obtain the result descriptor and buffer size.
Pass zero rows for a type check or the actual row count for allocation.
Call `te_matmul` with the same shapes and the actual row count.

This C99 example computes `[1, 2, 3] × [[1, 0], [0, 1], [1, 1]]`.
Save it as `product.c` in the crate directory (the one containing `include/`).

```c
#include "tensor_engine.h"
#include <stdio.h>

int main(void) {
    if (te_abi_version() != TE_ABI_VERSION) return 1;
    const uint64_t xs[] = {3}, ws[] = {3, 2};
    const float x[] = {1, 2, 3}, w[] = {1, 0, 0, 1, 1, 1};
    const te_batch a = {{TE_FLOAT32, TE_PLAIN, 1, xs}, x, sizeof x, 1, 0, NULL};
    const te_batch b = {{TE_FLOAT32, TE_PLAIN, 2, ws}, w, sizeof w, 1, 1, NULL};
    te_matmul_result type;
    te_error error;
    if (te_matmul_resolve(&a.descriptor, &b.descriptor, 1, &type, &error) != TE_OK) {
        fprintf(stderr, "%s\n", error.message);
        return 1;
    }
    float y[2];
    if (type.dtype != TE_FLOAT32 || type.byte_len != sizeof y) return 1;
    te_batch_output out = {{type.dtype, TE_PLAIN, type.rank, type.shape}, y, sizeof y, 1};
    if (te_matmul(&a, &b, &out, &error) != TE_OK) {
        fprintf(stderr, "%s\n", error.message);
        return 1;
    }
    printf("%.0f %.0f\n", y[0], y[1]);
    return 0;
}
```

Build on a Unix host with Rust and a C compiler. The explicit target
directory gives the same paths inside a workspace and in an unpacked crate.

```sh
cargo build --release --target-dir target
cc -std=c99 -Iinclude product.c target/release/libtensor_engine.a -lpthread -ldl -lm -o product
./product
```

Expected output is `4 5`. For each row, the left shape is `[n]` or `[k, n]`
and the right shape is `[n, m]`. The output is `[m]` or `[k, m]`. Use
matching floating types or a `TE_FLOAT32` left operand with `TE_INT8` or
weights in the encoding `TE_Q8_0`. The latter paths round the input in groups of up to 32
values and return `TE_FLOAT32`. Plain `TE_INT8` carries no weight scale.

## Use two-byte floating storage

Declare `Float16` or `BFloat16` in the graph. Supply `TE_FLOAT32` as
the descriptor dtype and `TE_FLOAT16_STORAGE` (2) or
`TE_BFLOAT16_STORAGE` (3) as its encoding. Each input element occupies
one native-endian, two-byte aligned word. Supply prepacked data. Plain
Float32 buffers use `TE_PLAIN` (0). The graph can multiply any two of
these formats or expand a stored input with `dequantize`. Both return
plain Float32. Existing descriptor layouts and encoding codes are unchanged.

## Run a model

```lisp
(graph
  (shared w Float32 (3 2))
  (per_row x Float32)
  (output (matmul x w)))
```

1. **Load.** Call `te_model_load` with the UTF-8 graph bytes, their byte
   length excluding the terminating NUL, and one `te_shared` per shared
   input in declaration order. Here `w` is the only shared input. The caller
   can release graph text and shape arrays after loading. Keep the shared
   data alive and immutable until `te_model_release`. The model also keeps
   its own rearranged copy of each floating-point matrix that it multiplies
   by on the CPU with 12 rows or more. Plan for up to twice the memory of
   the shared inputs.
2. **Inspect.** `te_model_input_count` counts only per-row inputs. Here it
   returns one for `x`. Use `te_model_output_count` to size the result array.
   The accessors of the dtype and the encoding take zero-based indices.
   A dtype of zero means an invalid index. Before all shapes are known,
   `te_model_output_shapes` returns the ranks and the known dimensions.
   `te_graph_shared_inputs` tells which weights a graph needs before loading.
3. **Resolve.** Pass per-row descriptors to `te_model_resolve` in declaration
   order. Allocate a `te_model_result` for each output. Its `shape` describes
   one tensor and its `byte_len` covers the whole batch. If a descriptor
   borrows the inline shape array, keep the result object in place.
4. **Execute.** Supply the corresponding `te_batch` and `te_batch_output`
   arrays to `te_model_execute`. Resolve sizes again when shapes or the row
   count change. The model stores no session state.
5. **Release.** Wait for all callers, release the model exactly once, then
   release the shared-input data. A failed load leaves the output handle unwritten.

The crate README includes a complete classifier using this lifecycle.

### Keep results between calls

`te_model_run` takes and returns `te_tensor` handles instead of the caller's
memory. With a device, the results stay in its memory, so a value that goes
from step to step is never copied to the host. A key-value cache of a language
model and the state of a recurrent network are such values.

1. Make the first inputs with `te_tensor_create`, which copies one tensor.
2. Call `te_model_run`. It allocates its outputs, so no resolve step is needed.
   Without a loop, pass `NULL` for `is_cancelled` and `context`.
3. Pass an output to the next call, of the same model or another one.
4. Use `te_tensor_type` and `te_tensor_read` for the results that you need.
5. Release every tensor once with `te_tensor_release`. An output can share
   memory with an input, which is freed with the last of them.

For a result that can be read during independent GPU work, call
`te_tensor_read_async(tensor, dst, bytes, &fence, &error)` with a
`te_readback *fence`. On success you may release the tensor. Keep the
destination allocated and untouched until `te_readback_wait(fence)`
returns. Call it once even when the next model fails or is cancelled.
It completes the copy itself if no further work runs. Metal can defer
the copy until the next batch of GPU commands is scheduled. Host and
CUDA and ROCm results complete immediately and return a null fence, which is
safe to wait on. Existing synchronous readers keep the ABI 3 interface.

Tensors are immutable and work without a device too. A tensor from a device
that is no longer selected is copied when a later call uses it. The memory of
tensors is not part of the limits below.

### Run a loop

`te_model_run` also runs graphs with a
[loop](../../tensor-engine-ir/docs/graph-language.md#loops). They are the
fastest way to generate a sequence, since the states never leave the engine.
The number of steps can depend on the data, so `te_model_resolve` and
`te_model_execute` reject such models. Check with `te_model_has_loop`.
Use `(collect (every 8) result)` to copy only every eighth result to the host.
Pass a function as `is_cancelled` to end a long loop early. The call then returns
`TE_CANCELLED`.

## Select a GPU

> **ROCm support is experimental.** We have tested this backend only in
> PantheonSim. We have never tested it on a physical AMD GPU.

Build one backend for the host. All use the existing ABI 3 header.

```sh
# macOS
cargo build --release --locked -p tensor-engine --features metal
cc -Itensor-engine/include caller.c target/release/libtensor_engine.a -lobjc \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders -o caller

# Linux
cargo build --release --locked -p tensor-engine --features cuda
cargo build --release --locked -p tensor-engine --features rocm
```

Call `te_gpu_set_device(0, &error)` once before running models. On macOS,
0 opens the default Metal GPU. On Linux, the index is the CUDA or HIP ordinal.
A negative index selects CPU on every build. Check the return code. A failed
selection leaves the previous device and cache intact. A successful change
waits for the current graph and drops the previous cache. Device selection
applies to the whole process. Concurrent GPU calls take turns.

On Metal, set `TE_METAL_BINDINGS=1` before `te_gpu_set_device` to reuse
dispatch plans and prefer prior buffer slots for eligible graph values.
Idle graph buffers can survive intervening model calls within the pool
limit. Releasing the final model trims idle buffers.
Set `TE_METAL_BINDING_TRACE=1` to print cumulative device counters on
model release and device teardown. The teardown record uses the maximum
UInt64 model ID. `allocations` and `peak_bytes` describe the graph buffer
pool. `builds`, `hits` and `slot_hits` count new dispatch plans, repeated
uses and successful matches to the prior physical slot. Read the latest
record for a device instead of summing records.

CUDA graph execution on a TE-owned stream reuses idle buffers of the
same size even with direct submission. Views and retained outputs keep
their allocations live. The pool releases idle storage under budget
pressure and when the last graph model is released. Streams supplied
through `te_gpu_set_stream` keep their existing allocation behavior.

On CUDA, set `TE_CUDA_REGION_REPLAY=1` before `te_gpu_set_device` to let
the runtime capture and replay eligible graph regions. The default is
direct submission. Caller-owned streams selected by `te_gpu_set_stream`
use direct submission. For diagnostics, set `TE_CUDA_REGION_TRACE=1`.
When a model that used the GPU is released, stderr reports cumulative
captures, replays and invalidations for the selected device immediately
before discarding that model’s graphs. The trace also reports kernel
argument blocks reused on replay (`reused`) and how many required a
node update (`updated`). Releasing the last such model trims the idle
buffer pool. For a group of models released
together, read the first record to exclude teardown. Selecting a new
device resets these counters.

A model with shared inputs can keep them resident until model release or
eviction. A step such as Float64 square root on Metal can run on the CPU
and transfer the values it needs. See [graph placement](../../docs/backends.md#verified-graph-placement).
Both [CUDA](../../docs/backends.md#expressions-on-cuda) and [Metal](../../docs/backends.md#expressions-on-metal) fuse eligible expressions automatically.

`te_matmul` and models without shared inputs use the
device only for products with a constant that has a cache key.

Set `te_batch::cache_key` for a constant input to a 16-byte cache key, with the
same value for the same contents. The device may reuse its copy of an input
whose key it has seen, so equal keys must mean equal contents. The key is read
only during the call. Pass `NULL` when there is none. The product then runs on
the CPU and nothing is cached. Call `te_forget_constant` with a key to drop the
copy when its contents are no longer needed.

The model cache has a 4 GiB limit. Direct products use a separate cache of
up to 4 GiB. Metal retains the most recent keyed right operand.

### Inspect and require GPU execution

Select Metal, ROCm or CUDA with `te_gpu_set_device(0, &error)`. The following
pair of calls opts into whole-graph execution with host buffers, including
models with no shared weights. It supports non-loop graphs. Each call
uses a fresh session without cached weights, input lookahead or tiling.
The existing `te_model_execute` placement heuristic stays unchanged.

1. Call `te_model_preflight(model, inputs, count, rows, budget, &summary,
   NULL, 0, &error)`. Each input supplies its descriptor, row count and
   constant flag. Data pointers may be null. The summary reports the
   number of materialized operations, CPU count, logical bytes copied in
   both directions and peak device working bytes.
2. For details, repeat with an array of `summary.steps` records and its
   capacity. Each `te_backend_step` gives a zero-based graph node, operation,
   first operand and result types, fusion flag and copies before that step.
   Views and absorbed nodes have no separate record. The summary includes
   final downloads. Check `fallback` for `TE_STEP_GPU`, `TE_CPU_UNSUPPORTED`
   or `TE_CPU_BUDGET`.
3. Provide the actual buffers to `te_model_execute_checked(model, inputs,
   count, outputs, output_count, budget, 1, &error)`. With the last flag
   set to one, a CPU operation returns `TE_RESOURCE_EXHAUSTED` before
   launching kernels or touching outputs. Zero permits mixed execution.
   Both modes require a selected device.

The budget is in bytes. Use `UINT64_MAX` for the remaining device allowance.
The check reserves no storage. Execution repeats the check under the device
lock so changes between calls cannot silently bypass a strict request.
The original CUDA pointer API and ABI 3 layouts are unchanged.
See the [C test](../tests/c/preflight.c) for a complete caller.

### CUDA and ROCm streams and device pointers

These entry points require CUDA or [ROCm](../../tensor-engine-rocm/README.md).
When both features are enabled, ROCm takes precedence. Pass HIP pointers
and a `hipStream_t` for `cu_stream` in ROCm builds. On Metal use host batches or opaque
`te_tensor` handles. `te_gpu_set_stream` selects a caller-owned GPU
stream that must outlive device selection.

`te_matmul_on_device` multiplies tensors that are already in the memory of the
device, and leaves the result there. It queues the product on a stream of the
caller and does not wait. The right operand is a constant with a cache key.

`te_model_execute_on_device` runs a graph with caller-owned GPU buffers.
It waits for prior work on the caller stream and synchronizes the graph
stream before returning direct results. Keep all buffers valid until the
caller stream finishes. Outputs must be disjoint from inputs and each other.
Use `te_model_check_on_device` to check operator support.

The graph reads nonconstant inputs and writes materialized results directly
when byte lengths are multiples of four and addresses are aligned to four
bytes, or to eight for 64-bit elements. Constants still come
from host memory. Views, duplicate exports, partial words and results evicted
under memory pressure can require copies. For repeated calls the device can
keep one private intermediate of up to 16 MiB matching an output size.
Caller memory never enters this cache.

### Concurrent CUDA graph calls

On Linux CUDA, `te_gpu_set_device` enables two independent streams for
host-backed `te_model_execute` calls with shared inputs. A synchronous
call waits for admission, then returns after the output is ready. Eligible keyed weights share immutable storage in the selected CUDA
context. The 2 GiB queue allowance includes up to 512 MiB of shared
weights and 768 MiB of working storage per stream. A worker can use
its local cache when an input cannot be shared. These allowances
describe tensor storage, including both retained and active reservations. Device
configuration, explicit caller-owned streams, resident tensor handles
and checked execution use their existing paths.

Set `TE_C_ABI_COSTS` before device selection to load a measured placement
table for that CPU, GPU and memory type. The normal host graph call
uses the same placement planner as Rust sessions. The table lists
contiguous Float32 operations and blocking transfer costs in nanoseconds.
For example:

```text
op matmul 1 512 512 7989 6383
upload 2048 4610
upload 1048576 81574
download 2048 4722
```

Operation columns are name, rows, K, N, CPU time and resident GPU time.
Supported names are `add`, `mul`, `exp`, `sum`, `softmax` and `matmul`.
Use measurements from the target machine. Unpriced operations or
transfers retain ordinary placement. Shared weights are loaded when
needed by a GPU operation. CPU plans use the caller's host copy.
The planner makes the decision after admission to a worker.

For CUDA host graphs submitted through the queue, the same file can
contain measured whole-graph alternatives. Each additional line has the
following layout.

```text
plan ROWS BUDGET_BYTES RESIDENT POLICY WARM_NS P95_NS SETUP_NS PEAK_BYTES | GRAPH_KEY
```

Use `whole`, `tile` or `stream` for the first comma-separated policy field,
`fused` or `separate` for the second, and `direct` or `replay` for the third.
Output-axis tiling and K-axis streaming apply to supported matrix products
under memory pressure. The planner requires a `whole,fused,direct`
measurement for the same conditions. It compares warm and setup time at
the observed reuse count, checks p95 and enforces the worker budget.
Include queue wait in the latency samples when comparing concurrent calls.

`GRAPH_KEY` is the resolved signature produced by the Rust runtime's
`execution_key`. `RESIDENT` contains one bit per input, in graph order.
A set bit means that an immutable device allocation was available when
the call started. `PEAK_BYTES` is the GPU working storage charged to the
worker, excluding reserved shared weights. A profile miss retains the
ordinary execution policy. Set `TE_C_ABI_WORK_BYTES` before CUDA device
selection to cap each queued worker's working storage at a smaller value
than the default of 768 MiB.

Set `TE_C_ABI_NUMERICS` before CUDA device selection to enforce a
numerical policy on queued host-output graphs.

| Value | Execution |
| --- | --- |
| `fast` | Use ordinary graph planning. This is the default for existing callers. |
| `deterministic` | Use the unpartitioned CPU graph on this host. Results depend on the host CPU and its kernel configuration. |
| `bounded:<absolute>:<relative>` | Run the selected plan and compare every output with the same-host CPU reference. |

For floating-point outputs, the bound is
`abs(actual - reference) <= absolute + relative * abs(reference)`.
Use finite nonnegative tolerances. NaNs must occur at the same positions,
infinities must have the same sign, and both signs of zero compare equal.
Integer and block-encoded outputs require exact storage equality. FP16
and BF16 elements are compared by their decoded value. Bounded mode
returns `TE_NUMERICAL_MISMATCH` without publishing candidate outputs when
a check fails. This mode computes a CPU reference on every call and
requires host storage for both sets of outputs.

The setting applies to the normal host-output graph call through the
CUDA queue. Resident calls, caller-owned streams and external output
buffers use their corresponding execution APIs.

For cancellation, allocate a one-shot handle with `te_query_create` and
pass it to `te_model_execute_cancellable`. Another thread can call
`te_query_cancel`. CUDA checks cancellation during queue wait and between
graph operations. Issued work drains before the call returns. CPU
execution and caller-owned streams check at the call boundaries.
Discard outputs on error and release the handle after both execution and
cancellation calls have returned.


## Decode columns

`te_decode` reads blocks of the ClickHouse codecs `ALP`, for floats, and `T64`,
for integers, as they are in the files of a table. A block compressed further,
such as `CODEC(ALP, LZ4)`, has to be decompressed first.

Set `dtype` to the type that the column has as a tensor. A block does not tell
it: `T64` stores `Enum8` without a sign, for example. Decoding fails with
`TE_DTYPE_MISMATCH` if the block has values of another width, if `ALP` is read
as an integer, or if `T64` is read as a float.

| ClickHouse | `dtype` |
| --- | --- |
| `Date` | `TE_UINT16` |
| `DateTime`, `IPv4` | `TE_UINT32` |
| `Date32`, `Time`, `Decimal32` | `TE_INT32` |
| `DateTime64`, `Time64`, `Decimal64` | `TE_INT64` |
| `Enum8`, `Enum16` | `TE_INT8`, `TE_INT16` |

A block can start or end within a value. The caller puts the blocks of a column
one after another, and checks the shape and alignment before passing the data to
a model. A graph can calculate with the integers after `convert`. `Float64` cannot
represent every integer above 2^53.

`te_decode_on_device` does the same with blocks in device memory, so that only
the encoded bytes are sent there. The caller gives the scratch memory, of
`te_decode_scratch_bytes` bytes, and one `uint32_t` for each block:

1. Queue the upload of the blocks, or their decompression, on a stream.
2. Call `te_decode_on_device` with the same stream.
3. Queue the work that reads the values.
4. Once the stream is done, check that all numbers in `failures` are 0. They do not tell
   a corrupted block from one of another type.

## Measure memory

`te_last_call_memory` returns the working memory of the last call on this
thread that computed something, as the most bytes in use at once, for the host
and for the device. It includes intermediate results, transfers, the workspace
of the kernels and the states of a loop. It leaves out the caller's memory and
what stays for the next call.

`te_device_constant_bytes` returns what stays on the device: the shared inputs
of all models, and the constants with a cache key. Add both for the memory that
the device needs. The CUDA or HIP context itself and unused memory in the pool of the
driver come on top, so tools like `nvidia-smi` show more.

## Memory and errors

- A descriptor contains the dtype, the encoding, the rank and a pointer to
  `rank` dimensions.
  Model inputs and results support up to `TE_MAX_RANK` dimensions. Rank zero
  denotes a scalar. A dimension of zero denotes an empty tensor.
- Give all batches the same logical row count. A nonzero `is_constant` means
  one stored input tensor. Outputs always store one tensor per row.
- Use exact byte lengths. Align plain elements to their size, which is one, two,
  four or eight bytes, and Q8_0 blocks to one byte. Store plain tensors in
  row-major order. Q8_0 stores columns of 34-byte blocks, each with a little-endian
  binary16 scale followed by 32 signed bytes.
- Inputs must be readable and initialized. Outputs must be writable and
  disjoint from inputs, shared inputs and other outputs. A null data pointer is
  permitted for zero bytes. Keep all argument storage valid through the call.
- Resolve, load and execute functions return `TE_OK` on success. On error,
  discard all output buffers. A non-null `te_error` receives a NUL-terminated
  diagnostic. Branch on the status code rather than parsing the message.
- Concurrent calls may share an immutable model. Give each call distinct
  output and error storage. Only the explicit asynchronous read can
  leave a write to caller memory pending after return.
