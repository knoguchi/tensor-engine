# tensor-engine-cuda

[![crates.io](https://img.shields.io/crates/v/tensor-engine-cuda.svg)](https://crates.io/crates/tensor-engine-cuda)
[![docs.rs](https://docs.rs/tensor-engine-cuda/badge.svg)](https://docs.rs/tensor-engine-cuda)

Run matrix products and graph operations on an NVIDIA GPU on Linux.
This crate exposes its device API only on that platform.

Read the [crate documentation](https://docs.rs/tensor-engine-cuda/) for the API.

## Example

Upload a constant weight matrix once, then multiply rows of features by it:

```rust,no_run
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::Device;

fn main() -> Result<(), TensorError> {
    let features = [1.0f32, 2.0, 3.0, 4.0];
    let weights = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
    let mut result = [0.0f32; 6];

    let device = Device::new()?;
    let matrix = device.upload(&TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2, 3]),
        data: BufferView::from_slice(&weights),
        rows: 2,
        is_constant: true,
    })?;
    device.matmul(
        &TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [2]),
            data: BufferView::from_slice(&features),
            rows: 2,
            is_constant: false,
        },
        &matrix,
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [3]),
            data: MutableBufferView::from_slice(&mut result),
            rows: 2,
        },
    )?;

    assert_eq!(result, [1.0, 2.0, 3.0, 3.0, 4.0, 7.0]);
    Ok(())
}
```

## Device memory

Keep the `DeviceMatrix` alive to reuse its weights. Each `Device::matmul`
call uploads the left operand, waits for the GPU and returns the result to
host memory. Floating-point sums can differ slightly from CPU results.

For integer products, use the same integer type on both sides. All eight
integer types use the same wide accumulation as graph products.
Use `Float32` with `Float32`, `Int8` or `Q8_0` weights, or `Float64` with
`Float64` weights. The build script compiles kernels to PTX. Set `NVCC`
if nvcc is outside `PATH` and `/usr/local/cuda/bin`. A build without nvcc
can run CPU tests and the limited Pascal backend.

### Pascal GPUs

Use `PascalDevice::new()` or `PascalDevice::with_ordinal(index)` with
`tensor_engine_runtime::DeviceSession` on a GPU with compute capability
6.1 or later. The driver compiles embedded PTX. This path requires neither
nvcc nor cuBLAS. The full `Device` keeps its existing hardware requirements.

The synchronous Pascal backend accepts nonempty, contiguous Float32 inputs
at offset zero. It supports equal-shape addition and rank-two matrix
multiplication. It also supports Slice, Transpose and single-axis sum,
maximum, minimum and product. Attach a fresh `PascalExpressions::default()`
to each resolved graph with `DeviceSession::set_fusion` to reduce sliced
or transposed Float32 inputs directly. With multiple logical rows, supply both addition inputs
per row and share the right matrix across rows for multiplication. Inspect
`prepare_backend` and call `require_device()` or execute with strict mode
to reject CPU fallback before submitting any work.

For an immutable matrix bank, use `WeightBlocks::select_resident` or
`WeightBlocks::on_device` with the same Pascal device. Call
`cached_product(x, bank, ids, [rows, slots, k, n])` directly with Float32
vectors and matrices and one resident UInt32 slot per row. This path
does not extend the set of operations accepted by the graph planner.

## Specialize repeated expressions

On the full CUDA backend, call `Device::enable_expression_specialization()`
before submitting work or set `TE_PTX=1` before device creation. The default
is off because the first use can be expensive. Reuse the same device for
many executions and inspect `Device::specialization_stats()` for module
loads, cache hits, failures and time spent generating and loading PTX.
Set `TE_PTX_STATS=1` to print those five counters (compiled, hits, misses,
failures and nanoseconds) to stderr at device teardown.

The CUDA driver loads generated PTX directly. No NVRTC library is needed.
The expression provider can specialize pointwise programs, checked stencil
gathers, and thread or warp sums with a Float64 accumulator and an optional
Float32 consumer. Programs containing exp, block reductions and unsupported
operations retain their existing kernels. A driver load failure also falls
back. Launch errors still propagate to the caller.

Each device retains up to 256 specializations including failed attempts.
Instructions, shape, strides and operand types identify a specialization.
Input addresses, offsets and scalar constants can change between launches.
A full cache still serves hits and uses existing kernels for new programs.
CUDA graph replay can bypass selection, so hits count dispatch selections
only. The driver may separately cache compiled code across processes.

## Dense F32 products

Direct calls and graph execution share the same dispatch for a left
operand with K features and a shared K × N weight matrix.

- One output row uses `GEMV`. Each block produces up to 32 adjacent
  columns, splitting the reduction across eight warps. Each warp loads
  eight weights ahead of the dependent FMAs, then handles any tail in
  the same reduction order.
- Multiple rows use `cuBLAS_SGEMM` when every row is stored and the
  dimensions fit the cuBLAS integer interface. The device reuses one
  handle on its stream with pedantic F32 math and zero workspace.
  Swapping the operand order gives the column-major product of the
  transposed views without copying the matrices.
- Repeated left rows and unsupported dimensions use the original
  `MatMul` kernel. The same fallback applies if cuBLAS is unavailable
  during initialization. An error during SGEMM propagates to the caller.
- Batches of matrices, and products of two per-row matrices, use
  `cublasSgemmStridedBatched`. Many small matrices stay on a kernel of
  the crate, which is faster for them.

Make `libcublas.so` discoverable by the dynamic loader before opening
the device. Check `Device::has_cublas()` to confirm initialization.
A graph profile reports the implementation in `OpProfile::kernel`.
The logical device budget excludes CUDA context and library overhead.
Selected matrix banks and quantized weights keep separate paths. Graphs use
cuBLAS DGEMM for F64 products, and `Device::matmul` a kernel of the crate.

## Dense Int8 products

For a Float32 left operand and a shared row-major Int8 weight matrix,
both `Device::matmul` and graph execution can use INT8 Tensor Cores.
The graph profiler labels the product `Int8_MMA`. The kernel needs
at least eight output rows, K and N divisible by 32, and at most
65,535 blocks of 16 rows. Other shapes keep their existing kernels.
Selected banks and Q8_0 use separate paths.

These products round the left operand to 8 bits. `(matmul x (dequantize w))`
does not, and reads the Int8 weights directly.

A warp produces 16 rows by 32 columns. Each lane transposes a 4 × 4
weight fragment in registers, so uploading weights needs no repacking
or extra device storage. Two signed 16-element products accumulate
into Int32 before applying the original Float32 scale for each group
of 32. The final tile masks stores for missing rows. Repeated constant
inputs use the original row period.

## Q8_1 activations and Q8_0 weights

For a constant Q8_0 matrix of shape K × N, use
`let w = device.upload_q81(&weights)?;` and pass `&w` to
`device.matmul(&x, &w, &mut output)?;`. Upload splits the column-major
34-byte GGUF blocks into signed codes and binary16 scales on the GPU.
It temporarily needs two copies. The resident matrix uses the original
byte count. Reuse it across calls to amortize packing.

This API opts into Q8_1 rounding for finite Float32 inputs. Within
each group of 32, the scale is the largest magnitude divided by 127.
Codes round to nearest with ties away from zero. The scale and scaled
sum are stored in binary16, so very small or large scales can underflow
or overflow. The ordinary `Device::upload` path retains Float32
activation scales and ties-to-even rounding.

A Tensor Core tile accumulates 32 signed products in Int32, then
applies both scales and accumulates in Float32. K must be a positive
multiple of 32. With K divisible by 128 and complete 32-column tiles,
the backend selects 32 × 32, 32 × 64 or 64 × 128 tiles. Other shapes
use a warp kernel with masked stores. The launch grid allows 65,535
row tiles. Constant batches reuse one computed result.

Custom graphs with resident packed buffers can obtain the kernel
and launch configuration from `Device::q81_gemm().select(m, k, n)`.
See `Q81Gemm::select` for the buffer layout and argument order.
This path requires no host transfer or additional device workspace.

## Grouped Q8 products

Use `device.upload_grouped_q81(&weights)?` to keep a constant Q8_0
bank of shape `[groups, K, N]` on the device. Store each matrix by
column in blocks of 32 values. K and N must be multiples of 64.

Call `device.grouped_matmul_q81(&x, &bank, &ids)?` on the same device
with contiguous F32 rows of length K. Each row selects the same positive
number of matrices. For two rows, IDs `[2, 0, 1, 1]` select matrices
2 and 0 for the first row and matrix 1 twice for the second. The call
quantizes rows to Q8_1, groups work by matrix and returns four F32 rows
of length N in selection order. Repeated IDs retain separate outputs.

To consume the product on the GPU, call
`device.grouped_matmul_q81_device(&x, &bank, &ids)?`. It returns a
`GraphBuffer` on the same stream. Pass it to
`tensor_engine_runtime::Device::enqueue` with an F32 operand of shape
`[selections, N]` and one batch row per input row. The buffer owns its
storage. It can feed multiple operations on this device. Finish the
queue and read only the values needed on the host.

When the inputs already reside on the GPU, use
`device.enqueue_grouped_q81(&x, &bank, &ids)?`. Both inputs are
`GraphBuffer` values on the same stream. Supply contiguous F32
activations and UInt32 IDs in row order. Graph buffers carry bytes
without dtype metadata, so the caller must use the correct element
types. The method checks lengths and stream ownership immediately.
It leaves both inputs unchanged. You can pass a previous grouped
product as the next activation buffer.

The GPU checks every ID before routing. Invalid IDs temporarily select
group zero to keep every output initialized. Call
`tensor_engine_runtime::Device::finish` before using the results on the
host. On `IndexOutOfRange`, discard the results of the queued work.
The status check transfers four bytes once per finish.

The [pipeline example](examples/grouped_pipeline.rs) sums selections on
the GPU. Run it with `--resident-inputs` to upload inputs once and
compare the result against the host-input API.

### Chaining grouped products

Call `device.enqueue_grouped_q81_chain(&x, &[(&up, &ids), (&down, &ids)])?`
to queue two products and receive the final `GraphBuffer`. Pass any
nonempty list of bank and ID pairs. Each selection becomes an input
row of the next stage. Reusing the same IDs means one selection per
row after the first stage. Different stages may use different IDs.

The method checks all buffer lengths, stream ownership and adjacent
matrix widths before launching. Each stage quantizes its F32 input
to Q8_1. Consecutive stages sharing an ID buffer and group count reuse
the checked route table within one call. Intermediate allocations are released after their consumers
are queued. Check `finish` before accepting the final result. One
four-byte status covers all queued stages.

The [chain example](examples/grouped_chain.rs) compares resident
intermediates with a host round trip after each product.

### Summing the final selections

Use `device.enqueue_grouped_q81_chain_sum(&x, &stages)?` when you need
one F32 row per original input. The returned graph buffer has shape
`[input_rows, final_width]`. Below 1024 original input rows the device
sums selections in order. Starting at 1024 rows the final GEMM adds
each selection directly to a zeroed row using F32 atomics. The count
is taken before selection expands the input. For example, two
selections followed by three selections per route contribute six
vectors to each sum. One selection needs no reduction kernel.

Use `enqueue_grouped_q81_chain_sum_fused` to avoid the expanded final
tensor at any input size. Addition order and
rounding can vary between launches. For reproducible sums, use
`enqueue_grouped_q81_chain_sum_ordered` to keep the expanded tensor
and reduce it in selection order.
You can pass the sum to another graph operation or download just the
sum. Check `finish` for deferred ID errors before accepting results.
For repeated sums on the same stream, create a
`tensor_engine_cuda::GroupedWorkspace::default()` outside the loop.
Choose the output lifetime to suit the caller.

- `device.enqueue_grouped_q81_chain_sum_borrowed(&x, &stages, &mut workspace)?`
  returns a `&GraphBuffer`. Queue consumers on the same stream before
  reusing the workspace. Rust prevents a second mutable borrow while the
  result is still in use. Repeating the same shapes after warmup requires
  no GPU allocations.
- `device.enqueue_grouped_q81_chain_sum_with_workspace(&x, &stages, &mut workspace)?`
  allocates an independent output that can outlive the workspace.
- `device.enqueue_grouped_q81_chain_sum(&x, &stages)?` releases scratch
  after each call.

The workspace reuses F32 products, packed Q8_1 activations and routing
storage. Each call reads the current inputs and validates IDs again.
Scratch grows as needed. The borrowed output is replaced when its element
count changes. Check `finish` for deferred errors. Use `workspace.bytes()`
to track retained storage and drop the workspace to release it.

Run the [chain example](examples/grouped_chain.rs) with `--sum` for borrowed
outputs, `--transient-sum` for per-call scratch or `--check-sum` to compare
against CPU sums.

### Capture a repeated sum

Use `capture_grouped_q81_chain_sum` when the shapes, bank addresses and
routing slots stay fixed. Each stage pairs a bank with an index into
the mutable ID buffer slice. The following two stages share slot zero.

```rust,no_run
use tensor_engine_cuda::{Device, GraphBuffer, Q81Bank};

fn replay(
    device: &mut Device,
    mut x: GraphBuffer,
    ids: GraphBuffer,
    up: &Q81Bank,
    down: &Q81Bank,
    batches: &[&[f32]],
    result_bytes: &mut [u8],
) -> Result<(), tensor_engine_core::TensorError> {
    let mut workspace = tensor_engine_cuda::GroupedWorkspace::default();
    let mut slots = [ids];
    let mut graph = device.capture_grouped_q81_chain_sum(
        &mut x, &mut slots, &[(up, 0), (down, 0)], &mut workspace,
    )?;
    for values in batches {
        graph.set_input(values)?;
        let output = graph.launch()?;
        output.read(result_bytes)?;
        graph.finish()?;
        // The CPU result is valid after finish checks the IDs.
    }
    Ok(())
}
```

Setup runs a complete chain to size the workspace and check IDs, then
captures the same operations on a private stream. Launches run on the
original device stream. Use a single stream for these buffers. Capture
rejects contexts with active cudarc multi-stream synchronization.
The returned graph borrows the device, input, ID slots, workspace and
banks. Drop it before changing the pipeline or resizing buffers.

Use `set_device_input` for same-stream F32 buffers or `set_ids` to
update a slot from a UInt32 slice. Unchanged inputs stay resident.
Launch returns a borrowed GPU result. Queue downstream reads before
the next launch and discard results if `finish` reports an invalid ID.
The [chain example](examples/grouped_chain.rs) accepts `--graph` and
`--check-graph` for replay timing and CPU verification.

### Cache several shapes

Create one `GroupedGraphCache::new(&mut device, &plan, capacity)?` for
a fixed sequence of banks and ID slots. The positive capacity counts
shapes. Each key contains the input element count and the ordered list
of ID slot lengths. Widths are fixed by the banks.

If shapes are known, use
`GroupedGraphCache::with_shapes(&mut device, &plan, capacity, &shapes)?`.
Each tuple contains the F32 input element count and a slice of UInt32
slot lengths. For width 512, eight selections and one shared slot,
`let shapes: &[(usize, &[usize])] = &[(128 * 512, &[128 * 8]), (4096 * 512, &[4096 * 8])];`
covers two sizes. The constructor validates the plan and reserves the
maximum product, packed activation and routing storage independently.
Include smaller ordered reductions when they need an expanded final
product. Reservation creates no graph entries. To keep every planned
graph resident, set capacity to at least the number of distinct shapes.

- Call `cache.prepare(&x, &[&ids])?` to upload current host values. It
  returns false after capturing a new shape and true after refreshing
  a resident shape. On a hit the next launch checks the new IDs.
- Call `cache.get(x.len(), &[ids.len()])` to borrow the matching
  `GroupedGraph` without copying data. It returns `None` on a miss.
  A hit reuses the last values unless you update them. Call
  `launch_or_reuse()?` to consume the checked warmup result on the first
  borrow after capture. Subsequent calls replay the graph. Always call
  `finish()?` before accepting the result. Release the borrow before
  switching shapes.
- The warmup result lives in the existing output buffer. Dropping the
  first borrow, uploading fresh values with `prepare`, changing inputs
  or IDs, or calling `launch` discards the reuse opportunity. Use
  `launch` to force a replay. Direct captures also support
  `launch_or_reuse`.
- Both operations update recency. Each successful `get` adds one use
  to a rolling window of 32 lookups across all shapes in this cache.
  Eviction preserves this history. Uploads and failed lookups add no uses.

When a new shape needs a slot or bytes, the cache admits it first and
keeps other graphs in descending order of estimated rebuild work times
one plus recent uses. It prefers more recent shapes on ties and skips
graphs that no longer fit. The estimate counts multiply-accumulates in
the mandatory warmup across all stages (ID count × K × N per stage).
It omits fixed capture costs and transfer time. This can favor an
expensive graph over several small ones and reduce the hit rate.

Each shape keeps its input, ID slots and exact-size output. All shapes
share one intermediate F32 product, packed Q8_1 buffer and route table.
The device stream serializes access. Scratch grows to the largest
requirement of each buffer and survives eviction. A larger shape
can move device addresses, so the cache records existing graphs again
before they can run. This also applies to inputs that exceed a reservation. A failed capture or rebind clears the
affected cache to avoid replaying stale addresses.

Use `cache.bytes()` to count shared scratch once plus all resident input,
ID and output storage. Shared bank weights, status, driver metadata and
unused pool capacity are excluded. Drop the cache to release the scratch
and entries or change the plan.

### Set a grouped cache byte budget

Use `GroupedGraphCache::with_budget(&mut device, &plan, capacity, &shapes, bytes)?`
to bound the storage reported by `cache.bytes()`. Leave room separately
for shared weights, status, other workloads and CUDA pool reservations.
The constructor adds the maximum scratch requirements to the largest
distinct planned entries up to capacity. If the total fits, it reserves
scratch. Otherwise allocation starts on demand. An empty plan of shapes
also starts on demand. The byte budget applies to unplanned inputs too.

On a miss, `prepare` first checks whether the shape fits alone. If it
does not, it returns `ResourceExhausted` without eviction.
When existing scratch alone prevents an otherwise feasible shape from
fitting, the cache drops all graphs and resets scratch. Callers using
`get` should be ready to upload evicted inputs again.

Custom CUDA graphs can use `device.grouped_q81()` to keep intermediate
results on device. SM75 uses synchronous loads. SM80 and newer devices
pipeline loads above 4096 assignments.

### Share grouped graph input and output buffers

Use `SharedGroupedGraphCache` when the shapes are known and run serially.
It reserves the largest input, each ID slot, the sum output and each
scratch buffer independently. The byte budget must cover all these
maxima. The constructor returns `ResourceExhausted` before allocating if
the plan is too large. Graphs are recorded on first use and stay resident.

```rust,no_run
use tensor_engine_cuda::{Device, Q81Bank, SharedGroupedGraphCache};

fn run_prefixes(
    device: &mut Device,
    plan: &[(&Q81Bank, usize)],
    budget: usize,
    x: &[f32],
    ids: &[u32],
) -> Result<(), Box<dyn std::error::Error>> {
    let shapes: &[(usize, &[usize])] = &[(128 * 512, &[128 * 8]), (4096 * 512, &[4096 * 8])];
    let device_stream = device.graph_stream().clone();
    let mut cache = SharedGroupedGraphCache::new(device, plan, shapes, budget)?;
    cache.upload(x, &[ids])?;
    for rows in [128, 4096, 128] {
        let (hit, output) = cache.run(rows * 512, &[rows * 8])?;
        let sums = device_stream.clone_dtoh(&output).map_err(|e| format!("download failed {e:?}"))?;
        cache.finish()?;
        println!("{rows} rows, hit={hit}, {} sums", sums.len());
    }
    Ok(())
}
```

Here `device_stream` is a clone of `device.graph_stream()` taken before
creating the cache. The example assumes that both smaller inputs and
their IDs are prefixes of the 4096-row upload. Counts are elements.
The first two calls consume warmup results. The last call replays the
128-row graph. Check `finish` before accepting the values.

For unrelated data, call `upload` before each run. A shorter upload
makes the old tail inaccessible. The output view borrows the cache and
covers only the requested result. Recreate the cache after a capture
failure. Use `GroupedGraphCache` for unplanned shapes, dynamic eviction
or independent per-shape values.

### Overlap grouped uploads and computation

Use `GroupedPipeline` when a sequence of batches has fresh host data.
Each `GroupedBatch` supplies F32 values and one slice per ID slot. Unlike
resident prefix replay, a batch always uploads both values and IDs.

```rust,no_run
use tensor_engine_cuda::{Device, GroupedBatch, GroupedPipeline, Q81Bank};

fn process(
    device: &mut Device,
    plan: &[(&Q81Bank, usize)],
    budget: usize,
    batches: &[GroupedBatch<'_>],
) -> Result<Vec<Vec<f32>>, tensor_engine_core::TensorError> {
    let shapes: &[(usize, &[usize])] = &[(128 * 512, &[128 * 8]), (4096 * 512, &[4096 * 8])];
    let mut pipeline = GroupedPipeline::new(device, plan, shapes, budget)?;
    pipeline.run(batches)
}
```

Keep the pipeline alive across calls to reuse its graphs. The constructor
reserves the shared plan first. It considers shapes in descending input
and ID size and fits a second set of inputs, ID slots and sums within
the remaining budget. If no complete second set fits, it tries a second
input and ID set alone. If neither fits, the pipeline runs serially.
Each shape and slot has its own graph because its addresses are fixed.

When adjacent batches can use different slots, a nonblocking stream
prefetches the next input and IDs. Another stream waits for the previous
graph and downloads its sums into pinned host memory. The compute stream
runs the current graph with shared scratch. The pipeline waits for each
input before launch and retires the previous download before its output
slot is reused. At the end of a run or when the next batch cannot switch
slots, it downloads directly into the final host vector. A failed batch
returns an error for the entire call. Recreate the pipeline after a
capture failure.

`bytes()` counts planned device buffers. `pinned_bytes()` counts separate
host staging storage for the maximum input, IDs and output when both
transfer directions are enabled. Allow additional host memory for all
returned vectors.

## Encoded columns

`Decoder` decodes blocks of the ClickHouse codecs `ALP` and `T64` from device
memory to device memory. It queues two kernels on a stream of the caller: one
finds the parts of each block, and one decodes a part of at least 4096 bytes
with 256 threads. `tensor_engine_cpu::codec` decodes the same blocks on the CPU.

## Graph execution

Pass a mutable `Device` to `tensor_engine_runtime::execute_on`. The runtime
manages separate buffers for each call. See the [backend guide](https://knoguchi.github.io/tensor-engine/docs/backends.html)
for supported graph operations and hardware tests.

Unprofiled graph computations share one ordered stream. CUDA synchronizes
at host transfers, checked selection status reads and session completion.
Dense graph kernels overwrite their full output, so allocation skips the
initial zero fill. Profiling still waits after each operation.

### Repeated batches with CUDA Graphs

For a fixed DAG, use `GraphPipeline::new` for Float32 or
`GraphPipeline::new_f64` for Float64. Pass a mutable device,
the resolved graph, shared input slices in declaration order, allowed positive
row counts and a device byte budget. Submit an ordered slice of `GraphBatch`
values, each with a planned row count and per-row input slices in declaration
order. `run` returns host values indexed by batch, output and element. Keep
the result and pass it to `run_into` on subsequent calls to reuse host storage.
See the [runnable benchmark](https://github.com/knoguchi/tensor-engine/blob/develop/tensor-engine-cuda/examples/graph_pipeline.rs).

The plan uploads shared inputs once and records one executable per supported
row count per slot. It allocates all tensor buffers before the first capture. The runtime
assigns each temporary to the smallest available buffer that fits after
its previous value’s last read. The first I/O slot fits the largest
batch. The second fits the largest planned size affordable with the remaining
budget. Separate streams can upload the next input and download the previous
output while the current graph runs. When the next batch cannot alternate,
the pipeline drains before continuing. A single slot still permits replay.

`bytes()` counts tensor allocations, excluding driver, allocator and graph
overhead. `pinned_bytes()` counts host staging only. `graph_count()` counts
executables. Construction fails if even one full slot cannot fit. Use
`DeviceSession` for mixed placement or unsupported graphs. Replay requires
nonempty tensors of one floating type, per-row inputs and computed per-row
outputs. Use `DeviceSession` for mixed types such as Float64 with UInt32
indices.
It supports dense CUDA kernels, reshape aliases and strided operations
requiring no extra workspace, including reductions and softmax.

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)
