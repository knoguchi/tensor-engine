# Memory management

The caller owns all input and output buffers. The runtime borrows them for
one synchronous call to `execute`, `execute_with`, `execute_packed` or `execute_on`. It allocates
temporary storage for intermediate results and releases it before returning.

## Check numerical results across execution plans

Apply `NumericalPolicy::execute` around a synchronous graph plan with host
inputs and outputs. The same wrapper can validate ordinary, partitioned
and prepared plans as long as the submitted plan finishes before it
returns. The CPU reference executes the original graph with the current
host's CPU kernels.

- `Deterministic` runs the CPU reference directly. Use it for repeatable
  evaluation with the same host and CPU kernel configuration.
- `Bounded` runs the selected plan and the reference, compares all
  outputs and publishes the selected result on success. Construct the
  bound with `Tolerance::new(absolute, relative)`.
- `Fast` runs the selected plan directly.

The bound for finite floating-point values is
`abs(actual - reference) <= absolute + relative * abs(reference)`.
Bounded mode reports the largest finite-element errors, checks NaN
positions and infinity signs, and requires exact integer and block
storage. It allocates two host output sets during validation. Use it for
synchronous checks where both outputs and the CPU reference fit in host
memory.

## Check a resource snapshot

Supply the resources available to your application with
`tensor_engine_runtime::resources::ResourceGraph`. Give each worker a new
incarnation when it restarts. Assign a single pool to CPU and GPU endpoints
that share physical memory. For discrete GPUs use separate pools.

```rust
use tensor_engine_runtime::resources::*;
let worker = WorkerId { node: 1, incarnation: 1 };
let id = ResourceId { worker, local: 0 };
let pool = PoolId { worker, local: 0 };
let memory = MemoryPool {
    id: pool, capacity: 8192, budget: 4096, live: 1024, reserved: 512, evictable: 256,
};
let cpu = Resource {
    id, backend: Backend::Cpu, pool, available: true, queue_ns: 0,
    capabilities: vec![Capability { key: "sum-f32-256", measured_ns: None }],
};
let graph = ResourceGraph::new(1, [memory], [cpu], []).unwrap();
assert_eq!(graph.candidates(&"sum-f32-256", 2048).count(), 1);
assert!(!graph.fits(&[(id, 2048), (id, 1024)]));
```

Use the built-in `Kernel` key for dense operations or supply keys that
distinguish all relevant input layouts and precision requirements.
Advertise only signatures supported by the selected backend. An absent
timing means the cost is unknown. Candidates are ordered by ID.
Pass each additional physical allocation once to `fits`. Live bytes include
evictable allocations until they are released.

Use `route` to find a path with the fewest directed links through available
CPU staging points. Check staging space separately. The host refreshes
the snapshot, reserves memory and dispatches work. Queries do not perform
discovery, transfers or reservations.

## Stream independent rows to an ordered sink

Use `tensor_engine_runtime::streaming::Stream<I, O>` when the host can
reproduce input ranges and commit an ordered output prefix. Each call
to `step` computes at most one tile or delivers one range. The host
chooses the executor, including any CPU or GPU plan. The executor must
finish writing the output before returning.

```rust
use tensor_engine_runtime::streaming::*;
use tensor_engine_runtime::resources::WorkerId;
use tensor_engine_core::TensorError;

struct Numbers;
impl Source<u64> for Numbers {
    fn read(&mut self, t: Task, x: &mut [u64]) -> Result<Readiness, TensorError> {
        for (v, row) in x.iter_mut().zip(t.start..t.end) { *v = row; }
        Ok(Readiness::Ready)
    }
}

// Single writer, one stage. The vector length is the commit cursor.
struct Output(Vec<u64>);
impl Sink<u64> for Output {
    fn cursor(&mut self, _: Stage, _: Attempt) -> Result<u64, TensorError> {
        Ok(self.0.len() as u64)
    }
    fn commit(&mut self, t: Task, _: Attempt, y: &[u64]) -> Result<Readiness, TensorError> {
        assert_eq!(t.start, self.0.len() as u64);
        self.0.extend_from_slice(y);
        Ok(Readiness::Ready)
    }
}
let stage = Stage { execution: 5, stage: 0, snapshot: 12 };
let attempt = Attempt { generation: 1, number: 1, worker: WorkerId { node: 0, incarnation: 1 } };
let window = Window { rows: 5, tile_rows: 2, input_width: 1, output_width: 1,
                      max_tasks: 2, bytes: 48 };
let mut stream = Stream::new(stage, attempt, window).unwrap();
let mut sink = Output(Vec::new());
let mut source = Numbers;
loop {
    let step = stream.step(&mut source, &mut sink, |_, x, y| {
        for (v, n) in y.iter_mut().zip(x) { *v = n * n; }
        Ok(())
    }).unwrap();
    if step == Step::Finished { break; }
}
assert_eq!(sink.0, [0, 1, 4, 9, 16]);
```

Set `bytes` for one input tile and at least one output tile. Budget
executor scratch, device allocations and external I/O buffers separately.
A pending sink stops reads. A pending source allows queued outputs to
drain. On `WaitingForSource` or `WaitingForSink`, wait for the corresponding
host readiness signal before calling again.

Keep the stage, snapshot, tile boundaries and computation fixed across
retries. To replace a worker, fence its attempt at the sink, assign a new
attempt and recreate the stream. Dropping the old stream releases its
buffers. Uncommitted work can run again. To prevent duplicate publication
after a crash, the sink must persist the output and advance its cursor
atomically while checking the active attempt. The example only keeps
state in process. A plain append followed by a separate cursor update
cannot provide that guarantee.

## Partition an output range across workers

Use `tensor_engine_runtime::partition::Partition::plan` with one
`streaming::Task`, a resource snapshot, an ordered list of workers
and a function that maps each fragment to its required capability.
The host selects the workers. Each plan covers just that output range.

- `Split::Rows` divides output rows and extends each input by the requested
  preceding and following rows. Halos stop at the full tensor boundaries.
- `Split::MatMul` with `split_k: false` gives each worker a slice of the
  left input and the whole right matrix.
- With `split_k: true`, each worker receives matching columns of the left
  input and rows of the right input. Each produces a full partial output.

Inspect `plan.parts()` for the required rectangles, directed routes and
byte counts. The planner checks the combined fragment inputs and results
against the worker pools. The host still needs to reserve space for those
buffers, staging, workspace and merging. Use the same dense element width
for inputs and partials. Keep the task boundaries and partitioning fixed
when retrying a fragment.

Return each result with its `PartialKey`. Call `plan.merge` with the
replies, an output slice and a reduction function such as `|a, b| a + b`.
It checks all replies before writing. Row fragments are concatenated.
Partial products are combined in increasing K order. Apply any bias or
activation once after merging. Floating-point rounding can differ from an
unsplit product. Publish only the complete merged range to the sink.

## Choose workers and reserve capacity

Create one `resources::Reservations` authority from a resource graph and
share its clones across sessions. Use `snapshot()` to see remaining
capacity including active leases. Supply measured costs for each candidate
fragment shape and each directed transfer link. Include local copies once,
either in the kernel measurement or as separate transfers.

Call `Partition::place` with a snapshot, a task, workers in logical order,
a nonzero grid spacing and a capability key function. The planner can skip
workers and assigns at most one contiguous fragment to each. It minimizes
the latest predicted completion time on that grid. A fragment's cost is
its queue delay, measured execution and serial transfers. Unknown costs
exclude that choice. Use explicit `Partition::plan` for unmeasured workers.
The grid applies to rows or to K when splitting a contraction. A larger
spacing reduces search time. Shared pools can increase the number of
states. The estimate excludes final merging and cross-worker contention.

Use `reserve(&placement.plan, &extra, ttl)` on the same authority.
Include any additional staging and scratch allocations as resource and
byte-count pairs. Reservation rechecks all pools under one lock. If it
fails, obtain a new snapshot and replan. Hold the returned guard until
all covered work has completed or device teardown is confirmed.

Check the guard before dispatch and before accepting results. On device
loss call `fail(resource_id)` to remove the endpoint from subsequent
placements and invalidate the previous generation. Expiry and invalidation
prevent further use through the guard check. They leave memory charged
until the guard drops. The host still owns device failure detection,
transport and conditional publication at the sink.

## Scheduling concurrent queries

Create a shared `QueryQueue::new(devices, total_bytes, max_waiting)`
for one GPU. Each device provides an exclusive execution slot. On CUDA,
provide separate streams for independent execution. Keep external streams
alive until all borrowers and the queue are dropped.

1. Create a single-use handle with `queue.query()`. It holds no reservation.
2. Call `query.execute(graph, inputs, outputs, budget)` on a request thread.
   The caller retains all borrowed buffers until return. The queue runs
   a new host-output device session with the requested budget. No work
   or allocation occurs on the GPU while the request waits.
3. Use `QueryReport::wait` for time to admission and `resources` for
   the call's transfers and memory. Discard outputs on any error.

A request needs one free device and its full reservation. Waiters run
in order of arrival at the admission lock. A smaller request can wait
behind a larger one even if it fits. Zero budget, an oversized request
or a full waiting list returns `ResourceExhausted`. Zero waiting slots
allows immediate dispatch only. The queue mutex is released during
execution. Existing direct execution APIs bypass this queue.

Share a reference to the handle with a cancellation thread, for example
via a scoped thread. `query.cancel()` returns true once if cancellation
wins the race with completion. Before dispatch it removes any pending
entry and wakes waiters. During execution the runtime checks cancellation
at graph operation boundaries and before output downloads. Already issued
kernels finish, so cancellation latency depends on outstanding work.
The slot and bytes remain reserved until the device drains. Cancellation
returns `ErrorCode::Cancelled` unless execution reports another failure.
`submitted_ops()` counts submitted graph operations, including CPU
fallbacks, and does not imply that a kernel has completed.

Use `queue.stats()` to distinguish current and peak reservations,
logical device bytes, running and waiting queries, cancellations and
rejections. Logical memory counts live storage owners and workspace
across active requests, excluding driver pools, device context,
backend staging and caller-owned host buffers.

## Allocate for a batch

Resolve the graph once per combination of input descriptors. The descriptor
describes a single value. The row count belongs to the execution.

| Buffer | Stored tensors for a batch of N rows | Lifetime |
| --- | ---: | --- |
| Shared input | 1 | Through the call |
| Per-row input marked constant | 1 | Through the call |
| Other per-row input | N | Through the call |
| Caller output, including a shared result | N | Caller-controlled |
| Materialized shared intermediate | 1 | Until its last reader |
| Materialized per-row intermediate | N | Until its last reader |

All batches report the same logical row count, even when storing one value.
Pass every input in graph order and every output in output order.
A shared input requires `is_constant: true`. Use `descriptor.byte_size(count)`
with the stored count and `descriptor.align()` for the alignment.

```rust
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

fn main() -> Result<(), TensorError> {
    let graph: Graph = "(graph (per_row x Float32) (output (mul x 2)))".parse()?;
    let input = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        rows: 3, is_constant: true,
        data: BufferView::from_slice(&[1.0f32, 2.0]),
    };
    let plan = graph.resolve(std::slice::from_ref(&input.descriptor))?;
    let descriptor = plan.output_descriptors()[0].clone();
    let rows = input.rows;
    let mut data = vec![0.0f32; descriptor.byte_size(rows)? / size_of::<f32>()];
    execute(&plan, &[input], &mut [TensorBatchOutput {
        descriptor, rows, data: MutableBufferView::from_slice(&mut data),
    }])?;
    assert_eq!(data, [2.0, 4.0, 2.0, 4.0, 2.0, 4.0]);
    Ok(())
}
```

## Storage planning

The runtime checks output descriptors, row counts and buffer layouts before
executing operators. It checks the sizes of required intermediates during
planning, before writing any output. A batch with zero rows still undergoes
input and output checks.

A reshape borrows its operand's storage. A contiguous slice of one stored
row can borrow a subrange. For a gather of whole matrices used only as the
right operand of eligible matrix products, the CPU and supported device kernels read
the selected matrices in place. The same holds for `(dequantize (gather w i 0))`
with shared `Int8` matrices, also if a reshape changes the dimensions of the
indices, on the CPU and on devices that convert the elements in the product.
Other operators may materialize an intermediate.

The planner tracks the final reader of each underlying buffer, including
readers through views. A result with a single destination and no other
readers can be computed directly into that destination. Otherwise it may
need a final copy. The same holds for a result on a device: it is downloaded
directly into its output, unless the output repeats a shared result for
several rows. Freed scratch buffers can be reused during this call.
The pool limits retained free capacity to 32 MiB. Live intermediates and
kernel workspaces are additional memory.

### Planning a recorded graph

`StoragePlan::new` runs the same ownership and last-reader analysis for a
resolved graph and a row count without borrowing input data. It uses the
declared input cardinalities. A recorder follows the original operations, so
it materializes slices and gathers and shares storage across reshapes.
`owner` identifies the logical storage, `byte_len` gives the value size and
`last_use` accounts for all aliases. Exported owners live through output
delivery, including exports through a reshape.

### Persistent physical buffers

`BufferPlan::new` uses the logical plan at the maximum batch size to bind
each materialized tensor to a physical slot. `binding` follows reshapes to
the slot of the underlying owner. Once the last reader precedes the next
writer, the smallest free scratch slot with sufficient capacity can hold
the new value. A smaller value uses only the prefix. Constants, inputs
and exported storage stay out of this reuse pool.

The backend walks `allocations()` before recording any graph. Allocate
`Allocation::Common` once for all sizes and multiply each `Allocation::Io`
width by the capacity of each I/O slot. The CUDA graph pipeline holds these
addresses until its executables are dropped. It orders scratch accesses
on one compute stream and fences I/O across streams. A backend with parallel
compute streams must enforce the same read-before-write dependencies.

## Keep packed weights on the CPU

A CPU product with 12 rows or more first copies its right matrix into panels.
Create one `PackedInputs` per graph and pass it to [`execute_packed`] to keep
these copies between calls. They matter most when each call has few rows.

- Only shared `Float32` and `Float64` matrices that are direct right operands
  of `matmul` are copied. The first product that needs a copy makes it.
- The copies take up to as much memory as the shared inputs until you drop
  the `PackedInputs`. Without memory for a copy the product still runs.
- Pass the same shared contents in every call. The runtime checks the type and
  shape, but not the contents. Create a new `PackedInputs` for new weights.
- Several threads can share one `PackedInputs`. Results do not change.

## Failures and reuse

Inputs must remain initialized and immutable. Outputs must be writable and
disjoint from inputs and from each other. On success every output byte is
initialized. On failure discard all outputs. For example, an out-of-range
gather index can be discovered after another result has been written.

Use distinct output buffers for concurrent calls. For a stateful algorithm,
pass state in and return its successor. For example, keep the previous KV
cache alive until the call succeeds, then hand the new cache to the next call.
If a tensor shape changes, resolve again before allocating the next outputs.

## Placement on one device

[`execute_on`] accepts a [`Device`] and a byte budget. It uses
the same validated storage plan as [`execute`]. The existing [`execute_with`]
path continues to handle cached matrix products independently.

For each operation the device reports the workspace it needs, or declines
the operation. To run on the device, all distinct operand allocations, the
result and the workspace must fit together. A view can pin a larger parent
allocation. Repeated operands and views of the same storage count only once.
A constant input occupies a single stored row. The budget covers logical
bytes within this call, excluding host memory, allocator overhead, other
calls and any backend-specific caches.

The runtime releases buffers at their final use. Under pressure it first
drops device copies that still have a host copy. It then copies live
device-only values to host scratch before releasing their device buffers.
Within each group the value needed farthest in the future goes first.
An evicted value returns to the device only when an operation needs it.

For example, adding a scalar F32 value to itself needs eight device bytes
for the input and output, assuming no workspace. Adding two distinct F32
scalars needs twelve. With an eight-byte budget the CPU handles the second
operation and a later operation may run on the device again.

A zero budget selects the CPU for the entire call. The CPU also handles
operations that the device declines and, by default, operations too large
for the budget. A transfer or kernel
failure ends the call. The runtime never retries a failed kernel on the CPU.
The caller receives host outputs, and all per-call device buffers are
released on return.

### Tiled matrix products

Enable `session.set_matmul_tiling(true)` to try smaller device calls before
falling back to CPU. The ordinary whole-operation path still runs first.
This option supports a Float32 vector of length K per row and a shared
Float32 matrix of shape K×N. Float64 inputs with a shared Float64 matrix use
the panel planner below with K kept intact. It applies to host-output
graphs, including intermediates. Explicit host inputs, whole-graph CPU
selection, resident execution and reordered branch schedules take
precedence.

A tile of R rows and C columns needs (RK + KC + RC) elements plus backend
workspace. Each element costs 4 bytes for Float32 and 8 for Float64. The
planner uses the remaining budget after live buffers and checks every
distinct edge shape before uploading anything. This mode keeps K intact.
Unsupported plans keep CPU execution.

For Float32, without calibration the planner prefers fewer device calls,
then fewer repeated uploads, then fewer column panels. Attach a `CostModel`
containing MatMul and both transfer directions to compare row and column
traversal. The search starts from both axes and includes balanced edge
tiles. It prices every tile shape and each copy, including smaller final
strips. Execution reverses the inner traversal on alternate passes to reuse
the last resident strip at each turn. Full-width tiles avoid packing weights
and scattering outputs. They take precedence when they need no more
submissions.

Exact tile measurements take priority. Missing copy sizes use linear
interpolation between samples, the smallest measured latency below the
range and the rate at the largest measured size above it. Missing
compute shapes use the minimum recorded MatMul latency plus the incremental
cost per multiply-add from the largest measured product. These estimates
apply only to tiles. When capacity forced a calibrated placement onto the
CPU, the planner can use tiles if their predicted cost beats the measured
CPU time. A CPU placement for a product that fits stays on the CPU.

Column splits require host packing and a staging buffer for the result.
The assembled result is on the host, so a later device consumer needs
a new upload. Device profiles include tile uploads and downloads.
By default each tile completes before the next one starts.
The model does not price packing or scattering explicitly. Very small
budgets can still be expensive. Tiling is disabled by default.

### Streaming a shared matrix along K

Enable `session.set_k_tiling(true)` for host-backed Float32 rows of shape
[..., K] and a shared [K, N] matrix stored as plain Float32, Int8 or Q8_0.
Float64 rows require a plain Float64 matrix of the same dimensions.
For integer rows, use the same plain integer type for both operands.
This opt-in path precedes M/N tiling when ordinary device placement
fails. It works with `execute` and `execute_streaming`. The latter
can group logical rows even when the shared matrix exceeds the budget.
The entire matrix must still fit in host memory.

Leading dimensions become independent rows. For R rows, C columns and depth
D, a floating-point product reserves (RC + RD) elements for the output and left panel at
the input precision, plus the weight panel rounded up to whole words and the
backend workspace. Every tail must fit too.

| Weight storage | Panel bytes | Contiguous direction |
| --- | ---: | --- |
| Plain Float32 | 4DC | All columns of each row |
| Plain Float64 | 8DC | All columns of each row |
| Plain Int8 | DC | All columns of each row |
| Float32 with Q8_0 encoding | 34(D/32)C | All K blocks of each column |

Float32 products with Int8 or Q8_0 weights quantize each activation row in groups of
32. Each K panel starts on a group boundary. Only the final Int8 group
can be short. The runtime copies complete Q8_0 blocks including their
scales. An explicit dequantization has different rounding semantics and
does not qualify for this direct 8-bit path.

The planner minimizes transferred bytes plus Q8_0 staging bytes, then
product count and column strips. At full depth, Float64 and 8-bit products
keep the activation on the device across column strips. Equal-sized CUDA
panels reuse allocations. Smaller strips can require packing on the host.
Multiple row tiles can repeat weight transfers.

CUDA accumulates dense partials with cuBLAS beta = 1. Float64 uses DGEMM
and keeps the accumulator in double precision. At the minimum 24-byte
panel budget, the CUDA test splits the dot product of [1, 1, 1] and
[1, 2⁻⁴⁰, −1] into three calls. It uploads 48 bytes and downloads just
the 8-byte result, 2⁻⁴⁰.

Metal keeps the Float32 output on the GPU using MPS or the small-product
kernels and uses software binary64 for Float64 panels. With Int8 or Q8_0
weights, CUDA applies the next scales to the previous Float32 result.
Metal computes the next panel and adds its Float32 partial during the
output store. Both return only the final tile to the host. Backends
declining device accumulation download each partial for host
accumulation in the output precision. Different addition orders can
change rounding. When no supported panel fits, ordinary CPU fallback
remains available.

Float64 and 8-bit panels use synchronous transfers even with
`set_k_pipeline(true)`. There is no calibrated CPU row split for K tiling.

### Integer products along K

CUDA and Metal support all eight matching integer types. Int8 × Int8 uses
exact integer products. The 32-element activation groups apply only to
the Float32 × Int8 path. An integer panel may end at any K position.

Each device tile retains a 192-bit accumulator per result across all K
panels. A carry out of 128 bits may be canceled by later negative terms.
The budget includes 24RC bytes plus the two input panels (RD and DC
elements, each allocation rounded up to a four-byte boundary). Only the
completed accumulators return to the host. The runtime saturates them
once into the original output type. Readback therefore costs 24 bytes per
result, independent of panel count. When no panel fits, the runtime uses
the ordinary CPU product.

Integer transfers are synchronous.
Short products can take longer than the CPU path.

### Double buffering K panels

Enable both `session.set_k_tiling(true)` and `session.set_k_pipeline(true)`
for host-backed CUDA execution with cuBLAS. The M/N pipeline switch
is independent. A backend can decline before any copies, and a panel
with depth one or covering the full K uses ordinary execution.

For planned depth D, each of two slots holds floor(D/2) slices of
both inputs. They share one R × C output. The upload stream waits
for the previous reader of a slot before overwriting it. The host
packs the next pinned slot during the current upload, fences the
upload before consuming it, then queues the next upload alongside
GEMM. Only the final accumulated tile is downloaded. The caller
waits for the full result.

Pinned buffers are cached by the CUDA device and grow to the largest
requested slot lengths. A full-width product can use close to the device
budget again in pinned host RAM, in addition to caller inputs. Column
tiles also stage the output. Allow for these allocations separately.

### Automatic K panel selection

Enable `session.set_k_tiling(true)` and attach a calibrated model with
`session.set_cost_model(Some(Arc::new(model)))`. The default policy
compares both schedules after tile selection. Explicit
`set_k_pipeline(true)` and `set_k_pipeline(false)` override this policy.
Call `set_k_pipeline_auto()` to restore it. Incomplete calibration, a
tie or a backend declining the pipeline retains synchronous execution.
`session.resources().k_pipelines` counts products that used both slots.

Calibrate these costs in nanoseconds on the target machine.

- `CostModel::k_panel_upload` records pageable upload including allocation
  and release. Use the lower quartile.
- `k_panel_staging` records the upper quartiles for packing into pinned
  memory, uploading from it and doing both concurrently. The concurrent
  probe captures memory bandwidth contention.
- `k_panel_compute` accepts a tiny completed GEMM cost as a launch
  estimate and derives time per multiply-add from a larger resident GEMM.

Both estimates charge every launch, including the shorter last panel.
Synchronous execution adds packing when operands are strided. Double
buffering charges initial staging and final compute separately. The
middle steps take the longest of concurrent staging and DMA, individual
stage times and the previous GEMM. Equal-depth panels are counted in
bulk, with separate prices for ragged edges. Both paths export the
same result. The comparison omits this shared cost.

### Pinned capacity and concurrent transfers

Use `CostModel::k_panel_allocation(bytes, ns)` for the time to allocate
and initialize a pinned slot. The planner compares required bytes with
`Device::k_pinned_capacity()` for each of the two weights, two inputs
and optional output. An undersized slot needs a full replacement.
The charge applies once per product, independent of the number of
panels. Each CUDA device instance owns its own cache. Other sessions
cannot borrow its slots. A synchronous choice leaves capacity unchanged,
so later calls may still need to pay for allocation.

Share one `Arc<CostModel>` among sessions using the same GPU.
`k_panel_upload_at` and `k_panel_staging_at` register per-session
timings at a given concurrency. Register both for each measured level.
A K product counts itself and other active K products using this model,
including explicit overrides, until completion or error. It chooses the
largest complete calibration level at or below that count. Each call
decides independently at entry. A later arrival can see more contention
than the first one. `DeviceResources::k_sessions` reports the maximum
count observed at entry. The counter excludes unrelated processes,
separate models and other types of GPU work.

Without these additional measurements, the original single-session
calibration applies with zero allocation charge.

### Overlapping tile transfers

With tiling enabled, call `session.set_tile_pipeline(true)` to let CUDA
overlap uploads and downloads with the current product. The session API
still returns only after the host output is complete. Other backends can
decline the optional `Device::pipeline_matmul` hook before submission.

CUDA keeps the outer operand on the device. It splits the inner extent
of each planned tile into two parts, allocating distinct input and output
slots for each half. Together these use the same space as the unsplit
tile. At a turn both parts of the final strip are reused. A single-element
tail drains the pipeline before consecutive uses of the same slot. A plan
whose maximum moving extent is one uses synchronous execution.

The calling thread stages the next input and waits for the current upload.
CUDA events let the upload and download streams wait for the previous
kernel while the compute stream starts the current kernel. The two copy
streams can then send the next input and return the previous output at
the same time. The thread waits for the download before scattering it or
reusing its buffer. Errors drain outstanding work before release. The
device retains copy streams and pinned host staging at the largest size
used per slot. This host memory is outside the GPU budget. Whole-width
outputs download directly to their destination.

Measure the extra kernel submissions with your own shapes.

### Sharing rows with the CPU

For tiled Float32 products, a session can let one reusable CPU worker
compute the final rows while the calling thread submits the leading
rows to the device. Both read the same immutable host weights and write
disjoint rows directly into the destination. The call waits for the CPU task before
return, including on a device error. The GPU plan is rebuilt for its
smaller product. Only device rows incur output downloads. Inspect
`OpProfile::shared_cpu_rows` to see the selected CPU row count.

The first split starts a private thread for this session. For a direct
shared weight input, pass a stable cache key to `execute` and change it
whenever the contents change. The CPU worker keeps one packed matrix
when the kernel supports packing and the CPU block has at least 12 rows.
A different input index, key or shape, or an unkeyed CPU task, discards
the previous entry. Intermediate weights never enter this cache.
`worker_stats()` reports starts, calls, cache fills, hits and current
and peak panel capacity in host bytes, outside the device budget.
`clear()` releases the worker and panels and resets these counters.

Enable tiling and supply a calibrated `CostModel` with MatMul, upload and
download measurements. In addition, register the following measurements
in nanoseconds for the target machine.

- `matmul_sharing` takes the full (M,K,N) shape, available GPU bytes,
  pipeline flag and `MatmulSharing` timings for CPU only, device only and
  dispatching an empty task and waiting for it.
- `matmul_worker` records elapsed time for a candidate CPU block
  (rows,K,N), including dispatch. The model
  scales measured full-device time by the ratio of predicted tile costs
  for the prefix and the whole product. It charges at least one weight
  upload and adds worker launch time on the device side. A split must
  finish sooner than both standalone measurements using the slower
  of the two concurrent branches.
- Optional `matmul_sharing_trials` records observed concurrent wall times for
  each proposed CPU row count. For that exact case the upper quartiles of
  measured candidates replace projections. This accounts for interference
  between CPU computation and transfer staging.

For separate first-call and steady-state estimates, supply warm timings
above and register two optional setup costs in nanoseconds.

- `matmul_worker_start(ns)` measures synchronous pool construction.
  This delays both branches until the session has a worker.
- `matmul_packing((k, n), ns)` measures preparation on the CPU lane.
  Only blocks at the packing threshold or larger pay this on a miss.
  An unkeyed weight always misses. A hit requires a live matching entry.

For a validated candidate, the estimate is
`startup + max(warm_concurrent, warm_cpu_block + packing)` on a packing
miss. Without a CPU block measurement, add the full packing cost to the
concurrent time. Hits use the measured concurrent time directly. For
projected splits, packing extends the CPU branch before comparison
with the device branch. Do not include setup in the samples as well.
Omitted setup costs default to zero for existing calibrations.

The planner minimizes the current call. A GPU-only choice leaves the
worker and cache untouched, so repetition alone cannot turn a skipped
CPU task into a cache hit. Clearing the session restores cold estimates.

Missing calibration or no winning candidate keeps ordinary execution.
Whole products that already fit take the original device path. This choice
is local to a tiled host-output call and does not automatically reserve
cores across simultaneous sessions.

### Concurrent tiled products

Use one `Arc<CostModel>` per shared CPU and device resource group.
For each shape, per-session budget, pipeline setting and concurrency
level, call `matmul_contention_trials` once with zero CPU rows and once
per candidate CPU block. Supply warm (start, end) times in nanoseconds
from one clock for a batch of equally busy sessions. Each session must
run the same number of calls. Omit warmups, barriers and idle time.

The model counts active tiled products from split selection through
completion, including GPU-only tiled calls. It uses the largest measured
level at or below the current count with both GPU and split samples.
An incomplete table falls back to a lower level or single-session costs.
The count can change between calls. Other models, processes and
non-tiled operations are invisible to this counter.

For a split, compare the upper quartile of call latency with the batch
duration divided by calls per session. Use the larger value so a slow
session cannot hide behind fast individual calls. After accounting for
startup and packing, the split must beat the lower quartile of GPU-only
latency and the existing CPU estimate. This decision concerns row
sharing only. Each session still controls its own memory budget.

### Mixed shapes in concurrent sessions

Use `CostModel::matmul_mixed_trials` for recurring mixes where the same
session count represents different amounts of work. Each entry pairs
a `MatmulWorkload` (M×K×N, available device bytes, pipeline mode) with
a CPU row count. Include each session once. Identical jobs must have
the same split. Supply independent warm batch durations in nanoseconds
divided by the number of calls per session, with equal counts per client.
Register an all-GPU batch and the alternatives before sharing the model.

The lowest median batch cost wins, with ties favoring the GPU control.
At each decision the model matches the sorted collection of active
tiled calls including duplicates. A complete match supplies the joint
plan's row count for this caller. The usual startup, packing and
standalone checks can still reject a split. Calls already executing
keep their plans. A missing or incomplete match uses count-based costs.
Only models with mixed samples lock the active list. The lock is
released before scheduling CPU or device work.

Validate the choices with staggered arrivals and departures before
deploying the table. The runtime does not enforce simultaneous starts,
reserve a global budget or infer costs for unseen mixes.

### Cost-based placement

Attach a machine-specific `Arc<CostModel>` with
`DeviceSession::set_cost_model(Some(model))`. Pass `None` to return to
capacity-based placement, the default. Fill the model once with
`operation` for each measured row count and pair of input and output
widths. Supply CPU and resident device wall times in nanoseconds. Use
`upload` and `download` for blocking costs by byte count. The placement
example in tensor-engine-cuda reads a calibration table.

The runtime computes a minimum cut before executing the graph. Each
operation can run on CPU or device. Its cost includes the operation time
on that side. If any reader needs the result on the other side, the plan
charges a transfer once for the entire storage owner. Repeated operands,
reshape aliases and branches can reuse that copy. Host outputs count as
host readers. A valid cached weight is already available on both sides.
The plan is rebuilt on each call after validating cache keys.

An unsupported device call or one that cannot fit its distinct inputs,
workspace and output is constrained to CPU. For multi-operation calls that may
exceed the budget, the planner simulates the cut using the executor's
eviction policy. It tracks validated cached weights, last readers, host
copies and device workspace without retaining the buffers themselves.
A clean eviction costs no download. A live device-only result needs a
download, and a later device reader can require another upload. The model
prices each copy by direction and size using the transfer table.

When these costs raise the estimate above the cut, the planner tries
moving one device operation at a time to CPU (up to the first 32 device
operations) and compares with all-CPU execution. This bounded search
can miss combinations. It excludes transfer overlap and reuse in future calls.

After a successful call, `DeviceSession::resources()` reports logical peak
device bytes, eviction count, bytes downloaded to preserve victims and
bytes uploaded again after eviction in this call. Peak includes retained
inputs, outputs and declared workspace. Allocator pools, driver overhead
and other sessions are outside the budget. Errors clear the counters.

Float64 profiles use `CostModel::float64_operation` with a separate
`Float64Op` table. For elementwise add, subtract and multiply, give
`[output_elements, 1, 1]`. For matrix products use `[M, K, N]` with
batch count folded into M. For sum, min, max and product use
`[outer, axis_length, inner]`. Include logical rows in outer. A scalar
literal has zero compute cost and participates in the same copy accounting.

The planner interpolates elementwise times and directional copy times
linearly by size. For unmeasured matrix products and reductions, it
chooses the nearest dimensions by squared log ratios, then scales both
times by the work ratio. Contiguous and strided reductions use separate
samples. Missing operation families and unsupported views revert to
capacity-based placement. Estimates outside the measured range can be
inaccurate, especially for skinny products and broadcast operands.

With `float64_fence`, one auxiliary vertex charges a completion wait
if any Float64 step uses the GPU. Eviction simulation includes the same
charge. This approximates one queue drain per graph. Multiple CPU/GPU
transitions can require additional waits.

The Float32 calibration covers dense Float32 row vectors with Add, Mul,
Exp, last-axis Sum, Softmax and a shared matrix right operand for MatMul.
Missing operation shapes or required transfer sizes cause the entire call
to use the existing policy. Resident-output calls, forced host inputs,
selected products and slice views keep their existing placement behavior.
The cut does not price replacements. A separate calibration can select a
whole graph before the cut runs.

### Cost-based fusion

Register `CostModel::fusion(&resolved, rows, costs)` and install both the
model and a `Fusion` implementation on the session. Measure `FusionCosts`
for the same device and implementation using the exact IR, input descriptors
and row count. Supply CPU wall time and the two device times in nanoseconds.
Use resident inputs and outputs for device times, including planning and
synchronization. Measure both logical peak byte counts including retained
weights. A new sample for the same signature replaces the previous one.

For a per-row result on the host, the runtime adds one download and each
required upload to both device alternatives. A shared input with a matching
slot, descriptor and content key has no upload charge. Discard alternatives
over budget. CPU wins ties, followed by separate kernels. The two GPU
variants have identical host transfers, so transfers affect CPU placement
while resident execution time and capacity determine the GPU variant.
The choice optimizes this call, without predicting future cache hits.

`DeviceSession::fusion_choice()` reports the preference before kernel and
memory checks. The backend implements the two variants via
`Fusion::select_priced`. The default compares ordinary operators with the
installed replacements. Multiple outputs, forced host inputs, resident
results, missing transfer sizes and unknown graph shapes retain the usual
policy. Calibrate again after changes to hardware, drivers or kernels.

#### Paired GPU calibration

Use `CostModel::fusion_trials` in place of `fusion` to add a default GPU
choice and pairs of end-to-end times in nanoseconds. Record each pair in
(separate, fused) order, alternating which runs first. Keep the cache state,
input shapes and host memory type representative of the caller. Use fresh
trials when those conditions change. Registration reduces the pairs to
one preference per signature. Inference does no trial runs.

When both GPU plans fit, switch from the supplied default only with at
least nine pairs and more than 5% savings in at least three quarters of
them. These thresholds are a conservative policy, not a confidence interval.
A single feasible device plan bypasses that preference. Compare the chosen
plan plus current transfers against CPU as before. Calls on CPU with an
unchanged cache can skip GPU placement when profiling and pool frequency
tracking are off.

CUDA can overwrite a typed, initialized output slice directly. The default
device path still clears output bytes. CUDA also clears raw or possibly
uninitialized views before obtaining a byte slice.

#### Interleaved CPU and GPU calibration

Call `CostModel::placement_trials` with observations in nanoseconds in
the order `[cpu, separate_gpu, fused_gpu]`. Alternate the order of execution.
Include varying input uploads and the result download in the device
observations. Keep shared inputs cached. The caller can supply the
previous GPU choice as the incumbent when refreshing a calibration.

The GPU preference follows the paired rule above. Of the feasible plans,
the selected GPU plan must beat CPU by more than 5% in at least three
quarters of observations, with nine observations minimum. Otherwise CPU
runs. A cold shared input adds its measured upload time. To avoid walking
the samples at inference, registration sorts the extra transfer allowances
for each variant and retains the value at zero-based index
`floor(trial_count / 4)`. Total additional uploads must be strictly below
that limit. No varying transfer is charged twice. The earlier APIs still
work with median-only or GPU-only tables. Keep calibrations representative
of host memory alignment and load.

#### Per-region fusion

Use `CostModel::region_trials` for one replacement ending at a required
operation. The operation can be internal, exported, or both. Register
one or more roots and install the model and fusion backend on a session.
Use the same graph, device, budget, row count and cache conditions when
collecting and applying the table.

For each root, alternate full graph calls with just that replacement
separate or fused. This includes the cost of shared transfers and live
values in context. Pass the times as (separate, fused) pairs in ns.
The return value is the preferred fusion flag or `None` for an invalid
root. Empty trials keep the supplied flag, useful for collecting each
variant or replaying a choice. A switch requires at least nine trials
and more than 5% savings in at least three quarters. Hold earlier
decisions fixed when calibrating the next root. This greedy procedure
can miss interacting choices.

An exact graph and batch match takes priority over whole-graph pricing
on host calls with ordinary input cardinalities and no forced host inputs.
`fusion_choice()` only describes whole-graph decisions. Use the session
profile to inspect actual replacements. Unpriced nodes keep backend
selection except that a downstream replacement cannot absorb a calibrated
root. Normal liveness, kernel eligibility and memory checks still apply.
The preference applies to the candidate at that root. Its producers can
still be fused independently. To change placement alongside fusion, use
the joint planner below.

#### Joint placement and fusion

For repeated host calls, install a fusion backend and a `CostModel` with
upload and download prices for each storage size. Build `JointCosts`
for the resolved graph and row count. Record CPU time for each ordinary
operation and device time for each eligible kernel. Use `None` to pin an
ordinary operation to CPU. For a fusion candidate, also record its name
and device time. Use `OpProfile::compute_elapsed` from synchronous
profiling to exclude transfers. Keep measurements specific to the backend.

Call `prepare_joint` with `JointSearch::Bounded`. Execute the returned
plan with unkeyed inputs. Reuse it while the session, shape and budget
stay fixed. If preparation returns `None`, use ordinary execution.
Missing operation prices, incompatible kernel names and missing required
copy prices can cause this fallback. Branch overlap, input prefetch,
tiling, selected or implicitly converted products and shared model pools
are outside this path.

For shared weights use
`session.prepare_joint_keyed(graph, inputs, keys, rows, budget, &costs, mode)`.
Pass the keys to `execute` on the returned plan. A key promises immutable
contents. Change it whenever the data changes. A hit requires the same
input slot, key and descriptor. Per-row inputs and missing keys are
transient. An over-budget cache is treated as empty, matching the session
reset on the next call. Preparation leaves the cache untouched.

The cut omits the initial upload for hits. Replay charges their device
memory immediately and retains keyed weights past their last read until
pressure evicts them. A clean copy can be dropped without a download.
If another reader needs it on the GPU, the estimate includes a fresh
upload. The objective covers this call only. It does not pay to prefetch
weights for speculative future calls.

When reusing a prepared plan, execution checks the current status of each
slot. A transition between transient, missing and resident triggers a
new search before computation. This includes key changes that turn hits
into misses. Replacing one missing key with another has no effect on
prices. Supply upload prices even for resident weights to cover future
evictions. If a refreshed search lacks required prices, execution returns
`InputMismatch`. Use ordinary execution as the fallback. Read
`joint_stats()` after execution for the latest decisions and
`resources().matched_weight_bytes` for the initial hits.

For each subset of priced replacements, the storage plan removes absorbed
operations and recalculates last readers. A minimum cut charges each
storage owner once per transfer direction. Fused kernels stay on the GPU.
Ordinary operations may run on either side when workspace and inputs fit.
The runtime replays the placement using the execution eviction policy,
including live spills, reloads and host exports. If this raises the estimate
above the cut bound, the search fixes a prefix of the decisions and flips
the next decision. Each new cut can move the rest together. A bound no
better than the incumbent eliminates that entire set of placements.

The bounded mode tests up to 64 fusion layouts and solves up to 64 cuts
per layout. With more than six roots it includes the two extreme layouts
and single changes from those extremes. Check `JointStats::complete`
on the returned statistics before claiming model optimality.
`JointSearch::Exhaustive` enumerates every feasible placement of each
legal layout in graph order for up to 16 operation and fusion decisions.
Both modes use the same ledger and price table.

#### Discover and reuse fusion candidates

Install the graph-specific backend with `set_fusion`. For a representative
batch call `session.fusion_candidates(&graph, &inputs, rows, budget)`.
The runtime walks back from every export using the same storage owners
and byte limits as execution. It probes the fused variant even when
the ordinary shape rule would leave the product separate. It returns
live candidates in graph order, skipping operations absorbed into larger
replacements. This is one maximal set, not an exhaustive enumeration.
Each candidate gives the root, backend name and whether ordinary selection
offers the same replacement. Use that default and paired measurements
with `CostModel::region_trials`. Discovery alone runs no timing trials.

After setting the model, call
`session.prepare_regions(&graph, &inputs, rows, budget)`. A successful
`Some` retains the selected programs and plan through an exclusive session
borrow. Pass fresh input batches, weight keys and output buffers to
`prepared.execute(&inputs, &keys, &mut outputs)`. The plan holds no
borrow of those buffers between calls. It reuses graph matching, selection,
storage and last-use analysis. Buffer checks, weight validation, allocation,
placement and evictions still run on each call. Use `prepared.resources()`
or `prepared.profile()` to inspect the result.

Drop the prepared handle before changing the graph, rows, budget, backend,
model or host constraints. A different row count, type, shape or constant
flag during replay returns an error and clears the weight cache. A missing
region calibration, forced host inputs, zero rows or budget, or a per-row
input supplied as a constant yields `None` at preparation. Use the usual
`session.execute` path in that case. Discovery and preparation apply to
host-output calls. Backends used with prepared execution must keep selected
programs valid across repeated submissions.

## Keep weights across calls

Use one `DeviceSession` per device to reuse immutable shared inputs.
Provide the host buffers on every call so the CPU can still run a step.
Give each shared input a 16-byte content key in graph input order. Use
`None` for mutable data. Change the key when bytes change, even when
reusing the same allocation or switching graphs. The runtime checks the
input position, key and descriptor. It trusts the caller to identify
contents and never hashes the weights. Per-row inputs are never cached.

This example assumes the graph declares features first and weights second.
The caller supplies a unique weight revision and a fresh batch each time.

```rust
use tensor_engine_core::{TensorBatch, TensorBatchOutput, TensorError};
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::{Device, DeviceSession};

fn run_batch<D: Device>(
    session: &mut DeviceSession<'_, D>,
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    outputs: &mut [TensorBatchOutput<'_>],
    weight_revision: [u8; 16],
) -> Result<(), TensorError> {
    let keys = [None, Some(weight_revision)];
    session.execute(graph, inputs, &keys, outputs, 64 * 1024 * 1024)
}
```

Create the session with `DeviceSession::new(&mut device)` outside the
batch loop. Weights enter the cache only on device use. Their bytes count
against the same budget as intermediate results, inputs and workspace.
A finished weight can yield its space to the next operation. Retention at
the end of a call does not guarantee a hit on the next call.

Inspect `session.cached_bytes()` between calls. A budget smaller than the
retained total clears the cache before placement. A zero budget, an error,
`session.clear()` or dropping the session releases all retained buffers.
The original `execute_on` remains a single-call API.

Use `session.set_host_inputs(indices)` to keep specific graph input positions
on the CPU across calls. This releases any cached copies of those inputs.
Operations that read their storage run on the CPU. Later operations that
read the resulting tensors can still use the device. Passing `[]` restores
automatic placement.

## Ownership across devices

Create one `DeviceBudgets` pool for a set of device IDs and byte limits.
Share clones between cooperating sessions. Use a consistent ID per physical
device, even when several workers submit on different streams. Independent
pools do not see each other's reservations.

```rust
use tensor_engine_runtime::DeviceBudgets;
let pool = DeviceBudgets::new(&[(0, 1024), (1, 512)]).unwrap();
let owner = pool.reserve(&[(0, 512), (1, 384), (0, 128)]).unwrap();
assert_eq!(owner.bytes(0), 640);
assert!(pool.reserve(&[(0, 128), (1, 256)]).is_err());
assert_eq!(pool.usage(0).unwrap().reserved, 640);
drop(owner);
assert_eq!(pool.usage(1).unwrap().reserved, 0);
```

A reservation combines repeated IDs and checks every device under one
lock. Unknown IDs, arithmetic overflow or insufficient space leave all
counters unchanged. Allocate after admission. Keep the non-cloneable
`DeviceLease` alive until the last use of its resources. In a struct,
declare it after the buffers it covers. Dropping the lease returns all
charges, including when initialization fails. No device work runs under
the pool lock. `usage(id)` reports the limit, current reservation and
peak reservation in bytes. These are logical commitments and can include
capacity for future allocations. Leave headroom for driver overhead,
allocator pools and workloads outside this pool.

[Granite expert batches](../../tensor-engine-llm/README.md#device-budgets-for-expert-batches)
use separate leases for rank allocations, coordinator scratch and each
live sequence. Tests exercise concurrent reservations on two logical
devices and cancellation and retry on a CUDA device.

## Share a budget across models

For serialized host-output graphs on one device, choose the scope of
the content keys. Keep model-local keys isolated with `ModelCache`.
When all callers agree on a global key namespace, use
`SharedModelCache::new(device, budget)` and call
`execute(id, working_set, graph, inputs, keys, outputs)`. Both interfaces
take a working set estimate including weights and transient storage.

### Sharing immutable weights

Equal 16-byte keys **must** identify equal immutable bytes across models.
Change the key when content changes. The runtime checks the full descriptor
(type, shape and encoding) and trusts the supplied key without scanning data.
Only required keyed Shared inputs participate. Repeated input slots and
different model IDs can reference one allocation. Per-row and unkeyed
inputs never enter this cache. The C API continues to use isolated keys.

The pool reserves space for the working set after subtracting hits. It
evicts idle allocations in least-recently-used order, removing all claims
on an evicted weight. Active hits stay charged once through completion.
If memory runs short the session can fall back to host computation.
`set_budget` trims immediately. `bytes()` counts unique retained bytes,
and the reported peak includes idle weights and the entry footprint.
Backend allocator reserves and device context memory are excluded.

Each successful nonempty call replaces that model's claims. Call
`release(id)` when retiring a model. The last owner releases the buffer.
For cancellation, pass a fresh `ModelRequest::default()` as the final
argument to `execute_cancellable`. A different thread can call `cancel()`.
Cancellation is cooperative at operation boundaries. Submitted work drains
before return. Discard outputs on error. No new claims are published and
admission evictions are not rolled back.

### Isolated model caches

Use one `ModelCache::new(bytes, policy)` per device for serialized requests.
Give each model a stable numeric ID. Continue to supply content keys for each
weight. Call `pool.with_session(device, id, working_set, |session, available|
session.execute(graph, inputs, keys, outputs, available))`. Estimate the
working set including this model's weights, activations and workspace.
The pool reclaims idle weights until the estimate fits or none remain.
It caps session placement at the remaining budget. An underestimate can
cause CPU fallback, while an overestimate can evict useful models.

The CUDA graph C API uses the default `EvictionPolicy::Lru`. Rust callers
can choose `EvictionPolicy::SecondChance`. When the oldest model had at
least one matching cached weight on its last execution, this policy moves
it to the back once and clears its protection. A new cold model starts
unprotected. `DeviceResources::matched_weight_bytes` counts validated
inputs before placement, even if a later step drops them.

For unequal model sizes, select `EvictionPolicy::WeightCost`. Populate a
`CostModel` with `upload(bytes, ns)` from the target host and device, then
call `pool.set_reload_costs(Some(Arc::new(costs)))`. This table prices
eviction independently of graph placement. The pool visits idle models in
LRU order. When the oldest model exceeds the remaining shortfall, it ranks
its weights once by ascending upload time divided by the smaller of weight
size and shortfall. Larger weights win ties, then lower input slots.
If any size lacks a measurement, every candidate uses bytes as its cost.
The pool drops weights in that order until it frees enough memory. The
surviving slots keep their model's position and undergo normal key and
descriptor checks on reuse. This greedy rule can free more than required.

Choose `EvictionPolicy::WeightFrequency` for repeated bursts. Each retained
weight records one bit per successful `with_session` call over the last
four calls to the pool. A first upload counts once. Multiple executions in
the same callback cannot add extra hits. Only matching slots, content keys
and descriptors carry history forward. Discarding a weight clears its
history. Trimming visits the least frequent weights across all idle models
first, then the least recent model, then the byte rule above within that
group. This policy ignores the calibration table. A previously hot weight
can displace a newer one until old accesses leave the window.

Use `pool.bytes()` for retained logical device bytes between calls and
`pool.evictions()` for the number of models fully evicted for capacity. Caller-owned resident
outputs, backend caches and allocation overhead remain outside the pool.
Lowering the limit with `set_budget` immediately trims idle models.
Call `release(id)` when a model retires. A failed callback discards the
active cache. Neither explicit release nor failure counts as eviction.

## Ordered device execution

A session returns only after the graph finishes. Within a call,
`Device::enqueue` can submit consecutive computations in order. Its
default implementation calls synchronous `compute`. A queued backend
must keep storage valid through its last use, even if the runtime drops
the buffer earlier. Ordinary uploads and downloads complete before returning.

For varying inputs outside profiling, the session can call
`Device::enqueue_input`. The caller may immediately reuse the source.
The default calls `upload`. CUDA stages nonempty inputs up to 32 KiB in
one lazily allocated pinned host buffer per device and queues the copy
on the compute stream. Reuse and destruction wait for pending copies.
Larger inputs and failed pin allocations use blocking uploads. The
host buffer is outside the GPU budget. CUDA drains producers before
a download smaller than 64 KiB and waits for the read before returning.

CUDA device downloads of 64 KiB through 1 MiB reuse a separate 1 MiB
pinned host buffer. The first eligible read allocates it. Reads below
512 KiB wait for a single device copy. Larger reads in this range use
256 KiB chunks of the same allocation. After the first chunk completes,
the CPU copies each completed chunk to the caller while the next transfer
writes to a disjoint region. The caller receives the final chunk before
the read returns. If pinning fails, the device uses ordinary downloads for
its remaining lifetime. Together with upload staging this reserves
at most 1,056 KiB of host payload per Device outside the GPU budget.
Direct calls to `GraphBuffer::read` bypass device staging.

With profiling disabled and a positive budget, the session calls
`Device::finish` on success and error. A deferred failure invalidates
the outputs and clears cached weights. A zero budget skips the queue.
Profiling uses synchronous `compute` so one node cannot inherit the
execution time of earlier submissions.

### Chaining resident graphs

Use `ResidentPipeline::with_shared_budget(device, budget, policy, capacity)`
on CUDA or Metal to give a chain of device-only graphs one budget in bytes. Submit a graph with a stable numeric ID,
input batches, optional device buffers, immutable content keys, row count
and working set. Pass a returned buffer directly to a later submission
on the same pipeline. Supply the full working set of each graph, including
its inputs. The pipeline accounts for previously registered storage.

For example, two overlapping 2 MiB views of the same 4 MiB tensor consume
4 MiB together, even when the tensor is also cached as a weight. Three
distinct 2 MiB weights and one 2 MiB result bring the total to 12 MiB.
A compact copy or a copy-on-write update needs room for separate storage.

When a new keyed weight and the result cannot both fit, Metal and CUDA
can use the fresh upload as the result of a single Float32 Add or Mul.
This requires an idle queue, one logical row, one direct output and
two equal-shaped inputs, one resident and one shared host weight.
Only the new device copy changes. The pipeline skips caching that copy
and retains the existing weights. Broadcasting and multiple outputs
use ordinary allocation and eviction.

Inspect `pipeline.memory()` for live bytes, pending bytes, peak reservations
including workspace, and model evictions. Cached bytes are part of live
bytes. The budget covers logical payloads registered with this pipeline.
It excludes allocator padding, free pool buffers and driver overhead.
External inputs enter accounting on submission. Keep related graphs on
one pipeline to share the accounting.

On CUDA, Metal and ROCm, a finite budget and a nonzero plan capacity let the
pipeline keep idle graph buffers across changes of shape. Use
`pipeline.pool_stats()` to compare new allocations and reuses before
and after a sequence. `reserved_bytes` includes both checked-out and
free buffer capacities. `free_bytes` is the reusable portion. These
values overlap the live payloads reported by `memory()`. Counting both
totals would charge active storage twice. A budget reduction trims idle
buffers first. Outstanding tensors can keep capacity above the new
limit until their last use. Backends without these counters return
`None`. An unlimited budget or zero plan capacity keeps the
backend's default recycling policy.

CUDA and ROCm recycle resident inputs and results on one device stream.
Buffers are matched by allocation size in whole 32-bit words. Reusing
storage creates a fresh logical identity. Views retain their original
allocation until the last reference is released. Pending readbacks must
complete before reuse. Borrowed addresses, separate input prefetch
allocations, captured bindings and kernel-private workspace are outside
these pool counters. A budget limits retained capacity, not the GPU
driver's own allocation cache. Use `with_shared_budget` for admission
control over the live working set.

Dropping the last handle releases live bytes. Queued work can keep a
reservation pending until `finish()` or reuse it for an equal-sized GPU
output on the same ordered queue. Under pressure, submission can wait for
completion and evict idle weights. If retained inputs and outputs leave
too little space, release unused handles or raise the budget with
`set_budget` before retrying.

With the original `ResidentPipeline::new` constructor, continue subtracting
caller-owned live outputs manually with `set_budget`. In this mode
`memory()` returns `None`.

With expression fusion enabled on CUDA or Metal, a Float32 `reduce_sum`
can apply a following elementwise expression without writing the sum to
an intermediate tensor. For example, `(sqrt (reduce_sum (mul x x) 1))`
takes the square root after combining all partial sums. The result must
have one element per sum. Returning the sum separately or sharing it
with another branch keeps the intermediate available. Kernel limits
can also cause the provider to use separate operations.

Look for `ReductionExpression` in a session profile. For a comparison
with ordinary expression fusion, set `TE_DISABLE_REDUCTION_FUSION=1`
before constructing the provider.

On Metal, use `tensor_engine_metal::Device::new()?.with_persistent_bindings()`
before creating a session or pipeline. For fused execution, reuse the
same `Expressions` provider or enable `ResidentPipeline::with_fusion()`.
The provider retains dispatch plans for compatible expression parts,
including strides, scalar parameters and threadgroup sizes. A change
in batch length or operand sharing recomputes these parameters. Dense
Float32 elementwise kernels also reuse matching dispatch plans.

Every dispatch still binds the current buffers and view offsets. Only
idle buffers can return to a slot, so a retained output remains valid.
Inspect `Device::binding_stats()` for plan builds, hits and physical slot
hits. Compare with `resident_pool_stats()` to measure new allocations.
These counters describe different resources. A plan hit may need a new
output buffer.

To enable automatic CUDA graph regions, call
`tensor_engine_cuda::Device::new()?.with_region_replay()` before constructing
a session or pipeline. For fused expressions also call
`ResidentPipeline::with_fusion()`. Direct submission remains the default.
Benchmark both on the intended workload. Short runs can spend more time
preparing and updating nodes than they save on launches.

The runtime groups adjacent dense Float32 elementwise kernels and eligible
fused expressions, including checked stencil reads. A transfer, eviction,
incompatible operation or output observation ends the group. A tight
budget can split it earlier to release pinned intermediates. Single
launches stay direct. Profiling and branch scheduling use direct submission.
The first occurrence runs directly, the second builds and launches an
executable, and later compatible calls reuse it. Keep the same graph or
pipeline slot across calls. Changing buffer addresses is supported. A new
region shape or kernel sequence can require rebuilding.

With replay enabled and a finite budget, the CUDA pool picks the oldest
available allocation of the exact requested size. Repeated regions can
reuse the same addresses even when buffers return in a different order.
A retained output or view keeps its allocation unavailable. Pressure can
reclaim idle slots. Cached arguments do not keep buffers alive. The runtime
checks arguments during binding and patches only changed nodes. If all
arguments match, it launches the graph without a second pass over nodes.

Read `tensor_engine_cuda::Device::binding_stats()` for the number of
kernel argument blocks reused on replays. The `updated` count is the
subset that required a CUDA node update. Both counters are cumulative.

Read `ResidentPipeline::region_stats()` for cumulative captures, replays
and invalidations. The first launch counts only as a capture. Plan hits
count a different resource. The CUDA device caches at most 256 region
entries. Driver memory for graph executables is outside the tensor budget.

On Metal and CUDA, a contiguous `slice` of a resident tensor can share
its storage with the next graph. For example, with one logical row,
`(slice x 0 2 4)` on a Float32 tensor of shape `[8, 64]` exposes rows
2 through 5. Use the returned descriptor `[4, 64]` and buffer together
as the next input. The buffer keeps the original allocation alive even
if you drop the input. Count the entire allocation once when budgeting
for several views. A small view can retain a large tensor.

Unaligned byte ranges may require a compact copy on the GPU. Inner-axis
slices and slices across multiple logical rows can also require a device
kernel to pack the result. Host outputs still require a download.

<a id="reduce-a-view"></a>
**Reduce a view.** Within a graph, enable the Metal or CUDA `Expressions`
pass with `DeviceSession::set_fusion`. On Pascal, use a separate
`PascalExpressions::default()` per resolved graph. For example, on an
input of shape `[5, 9]`, this sums rows 1 through 3 for each of columns
2 through 6 and returns a `[5, 1]` tensor per logical row.

```text
(graph (per_row x Float32)
  (output (reduce_sum (slice (transpose (slice x 1 2 5) 1 0) 1 1 3) 1)))
```

The profiler reports `StridedReduction` when the operation reads the
original allocation directly. This works for plain Float32, fixed-start
slices and permutations with `reduce_sum`, `reduce_min`, `reduce_max`
and `reduce_prod`. If the graph also returns the input view of the
reduction, the reduction consumes the copy needed for that output.

Metal and CUDA with stream-ordered allocation queue dependent graphs
without waiting at each graph boundary. The GPU runs the producer before
its consumer on the same queue. Drop intermediate handles after submitting
their last consumer. CUDA devices without asynchronous allocation retain
per-graph synchronization. Standalone `DeviceSession` calls still complete
before returning.

Call `finish()` before publishing any results. `download_output` also
drains the queue before host access. A failed submission or deferred
execution error invalidates retained weights. Discard all outputs since
the last successful boundary. Drop drains pending work but cannot report
errors. CUDA can also wait when a varying host input exceeds the available
32 KiB staging area or when uploading an uncached constant. Use resident
inputs to avoid these waits.

For a cancellable chain, use `run_cancellable` with a fresh `ModelRequest`.
The closure receives a chain with the same `submit` arguments as the
pipeline. Keep intermediate handles inside the closure and return the
desired result. Another thread can call `request.cancel()`. Cancellation
stops further submission at the next check, drains work already queued
and discards the returned value. It does not interrupt a running kernel.

```rust
use std::sync::Arc;
use tensor_engine_core::{TensorBatch, TensorError};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, ModelRequest, ResidentPipeline};

fn twice<D: Device>(
    pipe: &mut ResidentPipeline<D>,
    request: &ModelRequest,
    input: &TensorBatch<'_>,
    graphs: [Graph; 2],
    bytes: usize,
) -> Result<Arc<D::Buffer>, TensorError> {
    // Both graphs take one input and preserve its shape and type.
    let [first, second] = graphs;
    let args = std::slice::from_ref(input);
    pipe.run_cancellable(request, |chain| {
        let a = chain.submit(1, first, args, &[None], &[], input.rows, bytes)?;
        let b = chain.submit(2, second, args, &[Some(a.buffers[0].clone())],
                             &[], input.rows, bytes)?;
        Ok(b.buffers[0].clone())
    })
}
```

#### Asynchronous observation points

Use `ResidentChain::observe` when the host must check a value and the
next graph can run before that decision. For example, a simulation can
check a scalar for finiteness while computing the next grid. Select the
scalar or slice as a separate graph output. Only that buffer is read.

```rust
use std::sync::Arc;
use tensor_engine_core::{ErrorCode, TensorBatch, TensorError};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{ModelRequest, ObservationDevice, ResidentPipeline, ResidentStorage};

fn checked_step<D: ObservationDevice>(
    pipe: &mut ResidentPipeline<D>,
    request: &ModelRequest,
    initial: &Arc<D::Buffer>,
    input: &TensorBatch<'_>,
    graphs: [Graph; 2],
    bytes: usize,
) -> Result<Arc<D::Buffer>, TensorError>
where D::Buffer: ResidentStorage {
    let [step, next] = graphs;
    let args = std::slice::from_ref(input);
    pipe.run_cancellable(request, |chain| {
        // The first graph returns a same-shape state and one Float32 scalar.
        let a = chain.submit(1, step, args, &[Some(initial.clone())], &[], 1, bytes)?;
        let (b, _wait) = chain.observe(
            &a.buffers[1],
            |c| c.submit(2, next, args, &[Some(a.buffers[0].clone())], &[], 1, bytes),
            |data| {
                let scalar = data.try_into().map_err(|_| {
                    TensorError::new(ErrorCode::InvalidBuffer, "expected one Float32")
                })?;
                if !f32::from_ne_bytes(scalar).is_finite() {
                    return Err(TensorError::new(ErrorCode::InvalidBuffer, "invalid state"));
                }
                Ok(())
            },
        )?;
        Ok(b.buffers[0].clone())
    })
}
```

One observation can be pending on a chain. CUDA orders a pinned readback
after the producer on a separate copy stream. An outstanding index check
requires a producer wait before staging. Metal commits the producer and
waits for its command buffers before reading shared storage. Memory
pressure and backend operations can still cause earlier waits. Use
`observe_sync` to finish and validate before submitting costly work that
is unlikely to be needed.

Return speculative outputs from the closure. External side effects cannot
be rolled back. A rejected check aborts the request, even when the caller
catches the error. Queued work drains before the request returns.
Cancellation can race with a running callback. Publish only after
`run_cancellable` succeeds. Retry with a new request and the original
immutable state, keeping the original buffer alive until the decision.

#### Batching projections across alternating shapes

Use `ResidentPipeline::with_batch_stages()` for a graph that multiplies
several independent Float32 vectors by the same matrix. For example,
projecting each row of a tensor through two successive weight matrices
can use two matrix products and pass the intermediate matrix directly
to the second product. Contiguous rows can share storage. Permuted
rows can require packing. Matrix multiplication may round differently
from separate vector products.

```rust,ignore
let mut pipe = ResidentPipeline::new(device, budget, policy, 4)
    .with_fusion()
    .with_batch_stages();
pipe.set_batch_workspace(16 * 1024);
let out = pipe.submit(id, graph, &inputs, &resident, &[], rows, working_set)?;
pipe.finish()?;
let stats = pipe.batch_stats();
```

The same option considers rank-two Float32 products that share a
per-row input. For `W1 X` and `W2 X`, it stacks shared weights vertically
and splits the result along rows. For `X W1` and `X W2`, it joins columns
and splits along columns. Output widths can differ. To avoid repeated
packing, supply one shared weight matrix and slice adjacent ranges along
the join axis. With separate weights, each selected submission concatenates
them on the device. The planner prices that copy and materialized output
slices against saved input reads. The explicit
`ResolvedGraph::shared_input_products(max_width)` rewrite exposes the
candidate without applying the cost model.

The optional workspace limit applies to matrix scratch and extra live
storage. It is separate from the device budget, which still applies to
the complete graph. Zero disables grouping. The planner compares the
largest group and successively smaller chunks. It estimates repeated
weight reads saved, packing traffic and the extra peak from tensor
lifetimes. For shared-input matrix products, CUDA also accounts for net
additional launches. The default estimate comes from an RTX 4070 Ti SUPER.
Use `set_projection_dispatch_cost(Some((bytes, launches)))` after enabling
batch stages to specify the activation bytes equivalent to one launch
and the dispatch count per binary concatenation. Use `None` for byte-only
selection. Metal and ROCm start with byte-only selection. A changed
estimate selects a separate plan variant. A nonpositive saving or an insufficient budget leaves the
original products in place. A downstream comparison, conversion or
TopK can also prevent batching.

Keep enough pipeline slots for the active shapes. Alternating two
shapes under one graph ID normally needs two slots. Changes to the
graph, input descriptors, constant flags, row count or available memory
can require another variant. The planner distinguishes host-backed
constant weights from resident-only bindings. Changes in available
bytes reuse the plan while the same candidates fit. Crossing a
candidate's peak byte requirement triggers a new lookup. A hit reuses the program and binds the
current buffers. The cache retains no input values for batching.
Use `batch_stats().decision` to inspect the last choice, `width` for
the largest group and `hits` and `builds` for cumulative counts.
The estimated `peak_bytes` excludes storage already charged to the
shared ledger. Use `out.resources.peak_bytes` for execution accounting.

For a fixed loop, call `try_submit_loop` with the parsed program and
all step inputs, including initial states. A successful batch returns
one handle per collected tensor in step order and then collect clause
order. Keep the original executor for `Ok(None)`, for per-step
cancellation and for host decisions between steps. The planner cannot
combine separate submissions made by an external loop.

#### Joining graph submissions

Use `Graph::fuse_submissions` before issuing two consecutive graphs when
the second reads a private output of the first. In this example, bind
`x` and then `bias`. The backend can compute `x * x + bias` in one kernel.

```rust
use tensor_engine_ir::Graph;

let square: Graph = "(graph (per_row x Float32) (output (mul x x)))".parse().unwrap();
let add: Graph = "(graph (per_row a Float32) (per_row bias Float32)
                  (output (add a bias)))".parse().unwrap();
let joined = square.fuse_submissions(&add, &[Some(0), None], &[]).unwrap();
assert_eq!(joined.inputs().len(), 2);
assert_eq!(joined.outputs().len(), 1);
```

Each entry in the link list corresponds to an input of the second graph.
`Some(0)` connects the first result of the producer. `None` adds an external
input after the producer inputs. To keep the square as a second result,
pass `&[0]` as the last argument. Retained results follow consumer results.
Resolve and submit the new graph with the ordinary expression provider.
Build it once for repeated use. A join can still issue multiple kernels.

Keep submissions separate if the host must read, overwrite or cancel
between them. A retained output becomes available after both stages.
The API cannot change work already queued. Input types and shared versus
per-row bindings must agree. Consumer slices need fixed extents.

Set `TE_SUBMISSION_FUSION=1` to opt in for Qwen4 resident shared-expert
updates and eligible C API model loops. The loop path can pair steps
when both the step count and collection interval are even and state
shapes stay fixed. Conditional termination, cancellation callbacks,
unsupported bindings and observable intermediate steps keep the ordinary
path. This option is independent of CUDA PTX specialization.

#### Carrying state through a repeated region

Use `ResidentPipeline::repeat` when each step consumes the previous
step's result. Put the state tensors first in both the input and output
lists. Their descriptors must match and they must be per-row tensors.
The other inputs can change on each step. The remaining outputs are
observations. The pipeline resolves the graph once per call and binds
the new handles in order. There is no implicit readback between steps
on devices that support an ordered queue.

For example, take a graph with per-row Float32 inputs `s` and `x`,
a next state `s + x` and an observation `(s + x) * (s + x)`.
Given an uploaded `initial` handle and one uploaded handle per step
in `increments`, collect the squared state after every eighth update.

```rust,ignore
let region = RepeatedRegion {
    id: 42,
    graph: Arc::new("(graph (per_row s Float32) (per_row x Float32)
        (let* ((next (add s x))) (output next (mul next next))))".parse()?),
    inputs: &templates,
    rows: 1,
    working_set,
    sample_every: 8,
};
let result = pipeline.repeat(
    &region,
    std::slice::from_ref(&initial),
    increments.iter().map(std::slice::from_ref),
    |_, step, _| Ok(step == 19),
)?;
pipeline.finish()?;
```

Supply a `TensorBatch` template for each input with the correct shape,
row count and constant flag. Its host data can be empty. Use the same
working set as a single `submit`. With at least 19 increments the result
holds state 19 and observations 8 and 16. The iterator never supplies
step 20. An empty iterator returns the initial handles unchanged.

The callback receives a `StepBoundary`, the one-based step number and
all outputs. Use `boundary.download_output` to test a device value when
a host decision is required. This waits for queued work. Returning true
keeps the current update, including any sample due on that step. An
error drains the queue and returns no partial result.

Retained observations can be views of earlier states. Use
`with_shared_budget` to include their backing allocations in the
budget. For a known dense rank-one sequence with no intermediate stop
decision, `submit_scan` can still run the entire sequence in one kernel.

#### Updating a slice

Use `ResidentPipeline::update_slice` with two buffers on the same Metal
queue or CUDA stream. Both descriptors must have the same plain type
and agree on every dimension except the update axis. The patch length
on that axis determines the replacement extent for each logical row.
For example, replace rows 2 and 3 in a single 8×64 Float32 matrix.

```rust
use std::sync::Arc;
use tensor_engine_core::{DType, TensorDescriptor, TensorError};
use tensor_engine_runtime::{Device, ResidentPipeline, SliceUpdate};

fn replace_rows<D: Device>(
    pipe: &mut ResidentPipeline<D>,
    matrix: &mut Arc<D::Buffer>,
    patch: &Arc<D::Buffer>,
) -> Result<(), TensorError> {
    let target = TensorDescriptor::new(DType::Float32, [8, 64]);
    let source = TensorDescriptor::new(DType::Float32, [2, 64]);
    let update = SliceUpdate::new(&target, &source, 1, 0, 2)?;
    pipe.update_slice(matrix, patch, update)?;
    pipe.finish()
}
```

Reuse the checked layout for the same shapes, row count and range. Pass
the updated handle to the next submission. You can defer `finish()` to
the end of the chain on backends that support ordered submission.
An exclusive allocation needs no extra device storage. A shared target or a target that is itself a view needs
space for a full replacement after cached weights. Existing views keep
their original values, including when a view supplies the patch.
The returned `peak_bytes` counts additional live device storage. Account
for caller-owned buffers separately. Updates use 32-bit lane indices
with four-byte lanes when the range and pitch permit, otherwise bytes.

For cancellation, call `update_slice_cancellable` with a fresh
`ModelRequest`. It reserves a private result for a nonempty patch and
waits for completion before publishing. If cancelled, keep the original
handle and retry with a new request.

### Reusing plans across shapes

`ResidentPipeline` shares its plan capacity across graph IDs and input
shapes. For a graph alternating between two shapes, choose capacity
two or more to keep both plans. A new plan evicts the least recently
used variant at capacity. Zero disables retention.

Rebuilding an equivalent graph under the same ID can hit the cache.
Changing nodes, scalar bits or output order discards the variants of
that ID. Different input descriptors, constant flags and logical row
counts occupy separate entries. Shape resolution, storage ownership,
weight validity and placement are checked on every call. Changing the
budget does not invalidate the pipeline’s unfused structural plan.

Use `plan_stats()` to inspect hits, misses, evictions, invalidations and
current entry count. Call `set_plan_timing(true)` to accumulate lookup
and construction time. Compare snapshots around a workload.

For a `DeviceSession`, attach a `PlanCache::with_capacity(n)` after setting
the fusion provider. The default capacity is four. Session plans also
distinguish budgets, output residency and conversion support. Keep the
cache on one device and call `invalidate()` when changing fusion policy.
Calibrated or host-pinned calls bypass the cache.

### Independent branches

Enable `session.set_branch_overlap(true)` for host-output calls with
independent CPU and device work. The default is graph order. The option
uses the same device eligibility, host input restrictions, cache and
cost-based placement as ordinary execution. A backend must defer work
in `enqueue` to achieve concurrency. No extra CPU worker is required.

For example, suppose the graph computes two matrix products and adds
them. The first product runs on the CPU and the second on the GPU.
Once both products have their inputs, the session submits the second
product, computes the first on the calling thread and then runs the add.
An operation that reads a device result on the CPU waits at download.
Device consumers use stream order. The final session fence still runs
after errors. Output positions follow the graph declaration.

With branch overlap enabled, set `session.set_prefetch_limit(host_bytes)`
to allow early readbacks for intermediate results with CPU readers.
The default is zero. The planner marks a storage owner once across
views and repeated uses. It skips an immediate CPU reader. CUDA queues
a copy after the producer on a separate stream. A CPU reader waits on
the staging allocation's event and can start before unrelated kernels
finish. The limit covers pinned readback slots for this feature. The
device can retain idle slots for later calls. Dropping the device frees
them. Staging pressure, checked device indices and unsupported backends
can fall back to ordinary downloads. Inspect `resources().prefetched_bytes`
for the logical bytes submitted early. These replace ordinary transfers.

The scheduler treats storage owners as dependencies, so aliases, repeated
inputs, selected products and fused inputs use the same edges as the
lifetime plan. It prioritizes ready device calls, then ready CPU calls
with no device producers, then CPU calls that may require a download.
Last-use positions follow that order. Independent errors can consequently
surface in a different order.

When all planned buffers plus the largest workspace fit, this order
requires no eviction. Under tighter budgets the scheduler also tries
consuming newly ready results first. This can shrink a large intermediate
before the next branch needs its storage. Each operation must still fit
with its distinct inputs, output and workspace or it runs on the CPU.

The scheduler simulates graph order and each distinct candidate from the
same cached weights. It uses the execution policy for selecting victims
and accounts for host copies, spills, reloads and final exports. It rejects
orders that increase either direction of traffic, spill or reload bytes,
eviction count, or lose a weight retained by graph order. Among remaining
orders it minimizes total bytes transferred, then evictions, then logical
peak bytes. A tie favors device-first execution. Peak bytes can increase
within the budget when this avoids transfers.

Resident calls and per-operation profiling keep graph order. The scheduler
does not split an operation or predict concurrent elapsed time. Planning
runs on each enabled call, so compare both modes on representative inputs.

### Critical paths at fixed placements

Enable `set_branch_overlap(true)` and supply a calibrated
`set_branch_cost_model(Some(model))` to compare branch orders.
This table only prices scheduling. `set_cost_model` independently controls
placement. Passing `None` restores the ordinary branch scheduler.

The scheduler works backwards from exports. Each materialized operation
gets its execution cost plus the largest remaining cost among its readers.
Changing devices adds a transfer edge. Uncached graph inputs also contribute
upload time. Repeated reads and views use the same storage owner.

The runtime considers longest-path order, device-first order with ranked
siblings, shorter uploads before a long chain, and ready CPU work before
a blocking upload. It compares these and graph order with the ordinary
scheduler. A replay tracks a host clock and a device queue. A demand copy
waits for both. An early input copy can overlap queued kernels. Readbacks
are priced conservatively as blocking, even when readback prefetch is on.
The replay charges actual missing owners, spills, reloads and exports.
Each candidate must fit the budget, preserve retained weights and avoid
increasing transfers or evictions. Peak device storage may rise within
the budget. Only a strictly shorter predicted time changes the order.

`resources().branch_ns` reports the estimated ordinary and selected
times in nanoseconds. These exclude planning overhead. The estimates use
exact Float32 operation samples and interpolated transfer costs. Missing
samples, fused plans, MatMul tiling and the separate row-tile consumer
retain the ordinary policy.

### Prefetching host inputs

Call `session.set_input_prefetch_limit(bytes)` to allow up to that many
bytes of early uploads per step. Zero disables the feature by default.
The limit is independent of readback staging and the device budget.
The runtime looks one operation ahead in graph order or the selected
branch order. CPU consumers, cached inputs, already resident owners and
unsupported calls need no speculative upload. Profiling and resident
execution use their usual paths.

The current operation keeps its inputs, output and workspace. If there is
too little room, the planner simulates the next operation after releasing
last readers. It can advance clean evictions that the next operation
already needs. It never spills a live result just to start a transfer
early. Inputs that cannot fit stay on the demand path.

CUDA submits the copy to a separate stream after launching the preceding
kernel. The driver manages staging. The host waits on the copy completion
event before returning the buffer, so the source can be reused safely.
The previous kernel can continue during that wait. Uploads themselves
are serialized. A backend can decline before submitting any work.

`prefetched_input_bytes` in `DeviceResources` and `StreamStats` is a
subset of `uploaded_bytes`. Prefetching alone does not guarantee overlap.

### Overlapping row tiles

Enable both `set_branch_overlap(true)` and `set_tile_overlap(true)` on a
session before `execute_streaming`. A device producer can then work on
tile *i+1* while a scoped CPU worker consumes tile *i*. A synchronous
handoff bounds the pipeline to one tile in each stage. Each stage owns
its host buffers until it finishes. The worker writes disjoint output
rows in order and returns storage for reuse. The device stays on the
calling thread. On error the session drains both stages and clears the cache.

For each tile shape, the planner traces storage owners backwards from
device readers. CPU operators feeding a device call stay on the producer.
The remaining terminal CPU operators run on the worker. Only the last
device reader has to finish before an intermediate can move to host
storage. Under pressure the scheduler first exports allocations whose
remaining readers are all on the worker. This export counts as a spill
and can replace a later download. Repeated reads reuse one host copy.

The planner reserves keyed shared inputs and the working set of each
producer operation, allowing other live tiles to spill. It checks the
short final tile separately. This can admit wider tiles and raise peak
device usage within the specified budget. Host buffers are separate.

This path requires multiple independent row tiles, a crossing into a CPU
region containing all outputs, and enough full tiles to reuse a handoff
buffer after filling both stages. Smaller calls, inner-axis splits,
profiling, calibrated placement, fusion and MatMul tiling keep ordinary
streaming. Both switches default to off.

`StreamStats` aggregates evictions, spills and reloads across all tiles.
`consumer_tiles` counts handoffs. `concurrent_time` measures the intersection
of each producer call with the previous CPU consumption interval, including
copies and host overhead.

## Register fused device kernels

`DeviceSession::set_fusion` accepts a graph-specific `Fusion` implementation.
For a single logical row, `select` can offer an equivalent implementation
of a materialized output. For multiple rows, implement `select_batch`.
The default declines all batches to preserve existing single-row kernels.
CUDA `Expressions` uses the full owner stride for varying inputs and a
zero stride for constants. Each reduction operates within a row.
A `Replacement` lists earlier storage owners
in kernel argument order. Check graph identity, shapes and types before
offering a kernel. It must use no extra device workspace and produce the
original output descriptor. The default `Fusion::enqueue` waits for queued
producers before calling `compute`. A fusion on the same ordered queue can
override this method to submit directly.

The planner checks the budget and host restrictions before accepting a
replacement. It walks back from all outputs, preserving shared dependencies
and omitting operations whose results are no longer read. The original
graph remains available for smaller budgets and CPU execution. An accepted
kernel that fails ends the call. `OpProfile::fused` records its name.

## Profile graph operations

Call `session.set_profiling(true)` before `DeviceSession::execute`. Read
`session.profile()` after success. Each `OpProfile` identifies one materialized
node, whether it ran on the device, whether it consumed an implicit matrix
selection, elapsed time and transfer bytes. A selected product includes its
gather. A view that borrows storage has no separate event.
A backend can report the implementation of a regular device operation
through `Device::last_kernel`. The runtime records it in `OpProfile::kernel`
only when profiling. Fused replacements use `OpProfile::fused`.

Times use the host clock around placement, transfers, synchronous execution
and release. Upload and download counts cover runtime payload bytes charged
to the triggering operation. They exclude backend-internal transfers and
final output export. Graph resolution, initial placement, output export and
other work outside the node loop are outside these times. A zero budget
profiles the host path. The next call or disabling profiling discards the
events. Profiling defaults to off.

## Sharing a device budget across sessions

Use this API for long-lived sessions with their own CPU workers, packed
weights and cost models. Use `QueryQueue` for cancellable queries with
a bounded waiting list and queue-owned devices.

Reserve persistent allocations with `QueryQueue::try_retain` before
uploading shared weights. The returned handle releases the retained charge
when dropped. Admission considers retained bytes and active leases under
one limit. Drop a retained handle after its device allocation and every
lease that can access it have been released.

To share capacity with existing multi-device owners, use
`SharedDeviceBudget::from_pool(&budgets, device_id)`. Each handle for
that ID joins the same FIFO. A nonblocking `DeviceBudgets::reserve`
cannot bypass queued sessions. Release any leases that the request
needs before waiting. An unrelated device can still make progress.

For independent accounting, create one `SharedDeviceBudget::new(capacity_bytes)` for sessions on the
same device. Pass a shared reference (for example through an `Arc`) as
the last argument to `DeviceSession::execute_shared` after the usual
`execute` arguments. Use host inputs and outputs and an empty device
cache. Clear an existing cache before joining. Continue to use separate
device handles so a waiting thread holds no lock needed for completion.

The pool reserves the effective per-call byte limit before planning.
The oldest request runs when it fits, and more requests enter whenever
space permits. Requests larger than capacity return `ResourceExhausted`.
A zero budget bypasses admission. Success returns the reserved bytes and
queue wait. `usage()` reports current and peak reservations. Each call
releases its device cache before returning the reservation, including on
errors. CPU packing and worker reuse remain available across successful
calls. FIFO can leave space unused behind a large request.

This opt-in limit covers logical runtime buffers. Reserve separate
headroom for device contexts, allocator pools, resident outputs, other
processes and calls outside the pool. The pool does not query free VRAM
or cancel queued requests.

## Streaming a graph

Call `session.execute_streaming(graph, inputs, keys, outputs, budget)` with
the same host bindings as `execute`. The call completes the whole graph for
each tile before advancing. It borrows input and output ranges in place.
Callers still provide the full host inputs and outputs. Only summaries of cross-tile operations
need to span tiles. A stable content key for a shared input permits reuse
on the device across tiles and later calls.

The planner searches logical row counts using storage ownership, last
readers, shared inputs and backend workspace. Logical rows are independent
for every IR operation, including reductions, views and index operations.
Each tile uses ordinary placement, so a host-only operation, fusion or
eviction can change the measured footprint. The device budget still applies.
A zero budget selects ordinary CPU execution.

When even one row is too large, the IR can build a new graph for slices of
the leading tensor axis. Interior varying values must preserve that axis.
Matrix products can split the left operand with a shared 2-D right operand.
Elementwise operations must preserve alignment. A reshape must
preserve the leading extent. Concatenation and slices must stay inside each
tile. Fixed input shapes are checked before specialization.
Tail tiles are resolved separately.

When the leading layout cannot fit, `ResolvedGraph::axis_tiles` enumerates
one dimension at a time in input order. Transpose maps each output axis
back to its source. Binary operations align trailing axes and leave
broadcast dimensions of size one intact. A fork uses one range for all
consumers. The runtime tries the first legal dimension that fits, then
chooses its largest fitting width. It gathers disjoint input strips and
scatters output strips at the original strides. A tile crossing a sum
moves its reduction dimension to the front before exporting wide partials.
This path uses transient buffers without persistent weight keys.

Every output must either carry the range or merge its partials. The
planner rejects coupled axes such as a square matrix added to its own
transpose. It also avoids splitting through arbitrary gathers, encoded
inputs and matrix contraction axes. Ordinary per-row execution and CPU
fallback remain available and may require a large host allocation.

`StreamStats` reports tile count, maximum rows, optional split extent,
total logical transfer bytes including exports and maximum device bytes.
Session profiling and `resources()` describe the last tile. On any error
discard every output, including completed prefixes.

### Streaming beyond host memory

Use `DeviceSession::execute_host_stream` when the complete input or
output cannot reside in host RAM. Supply a resolved graph, logical row
count, host tensor budget, device budget and a `TileIo` implementation.
The [CUDA example](../../tensor-engine-cuda/examples/host_stream.rs)
generates input on demand and verifies every output without retaining it.

- `read(input, offset, dst)` fills the whole byte range or returns an
  error. Offsets start at zero in each input slot and use its declared
  storage encoding. A shared input has one copy across rows. Reads of
  the same range must return the same data.
- `write(output, offset, src)` consumes a contiguous range. Offsets
  increase in order within each output slot by default. Return true from
  `random_writes()` to accept disjoint strips in any order when tiling
  inner output axes. Different slots can be
  interleaved. The slice is valid for the callback only.
- `cancelled()` supports cooperative cancellation between tiles and
  callbacks. A callback error stops execution. The caller must discard
  partial output and restart from offset zero on retry.

The runtime reuses aligned input and output buffers. It bounds logical
tensor storage conservatively by counting each graph value, output,
reduction buffer and retained summary. The host budget excludes metadata,
backend-private workspaces, driver allocations and storage owned by the
callbacks. A zero device budget uses CPU execution. `HostStreamStats`
reports reserved tensor bytes, source and sink traffic, and aggregate
device statistics. Read bytes include repeated passes.

When a single logical row exceeds the host budget, the runtime tries
compatible single-axis tiles. A reduction can produce a summary for a
later pass. Vector softmax reads the source for maximum, shifted sum
and normalized output. Shared weights must fit with a minimum tile
unless the IR can turn them into matching row strips. An unsupported
split or insufficient budget returns `ResourceExhausted`. The caller
never has to allocate the full input as a fallback.

### Storage-backed shared weights

For a single MatMul of a per-row input and a shared matrix, enable
`set_k_tiling(true)` before `execute_host_stream`. When the complete
weight and one row cannot fit in host memory, a supported device can
keep the partial product and request weight panels through `TileIo::read`.
The [file example](../../tensor-engine-cuda/examples/storage_panels.rs)
uses positional reads. Return an error for a short read and keep the
source immutable for all passes and retries.

The host reservation includes a batch of activations and unpublished
outputs, one aligned weight panel, packed activations and result scratch.
At least one logical activation and output row must fit with the minimum
panel. The device budget excludes room already held by cached weights.
The same K planner handles dense, integer and encoded products. Q8_0
ranges use physical column-major blocks. Noncontiguous strips may require
several reads per panel. This synchronous path never caches a partial
weight or publishes an incomplete sum.

Cancellation is cooperative between reads. A blocking read or submitted
device operation may finish first. Discard any completed row batches on
failure and start a new call at row zero.

### Fetch selected weight blocks from storage

When you already know the matrix IDs on the host, load only the required
slices of a bank shaped `[E,K,N]`. `WeightBlocks` accepts a `TileIo` source
and an input slot. On Unix, `WeightFile` reads one immutable tensor from
a byte offset using positional reads. The file must use the tensor's native
storage layout. Keep the cache bound to that exact immutable source.

```rust
#[cfg(unix)]
fn load(file: std::fs::File) -> Result<(), tensor_engine_core::TensorError> {
    use tensor_engine_core::{DType, TensorDescriptor};
    use tensor_engine_runtime::{WeightBlocks, WeightFile};
    let bank = TensorDescriptor::new(DType::Float32, [32, 256, 256]);
    let mut cache = WeightBlocks::new(WeightFile::new(file, 0), 0, bank, 2 << 20)?;
    let weights = cache.select(&[17, 3, 17, 4], 1 << 20)?;
    assert_eq!(weights.descriptor.shape, [3, 256, 256]);
    assert_eq!(weights.indices, [2, 0, 2, 1]);
    Ok(())
}
```

Resolve the graph with `weights.descriptor` and bind `weights.data()` as the
shared bank. Bind `weights.indices` using the original UInt32 index shape.
The compact bank contains slices 3, 4 and 17 in that order. The first
two are fetched together. Use the remapped IDs for every consumer of the
compact bank. Omit device cache keys unless they uniquely identify the
source **and** the exact ordered selection.

The constructor's budget caps retained host payload. A budget below one
slice disables caching. The second argument to `select` caps the compact
payload per result. Allow additional space for alignment, index metadata,
and any previous results still alive. If the selected slices do not fit,
split the request. Dropping the result releases its staging. The cache
evicts least-recently-used entries to stay within its budget and `clear()` empties it.

The runtime checks cancellation between reads. A failed read publishes
none of that range. Retry with the same cache to reuse earlier complete
blocks. `hits` counts distinct cached slices and `read_bytes` counts bytes
requested from the source on the successful attempt. These counters are
independent of filesystem caching and GPU transfers. Prefer a single
whole-bank read when most blocks are needed and seek cost dominates.

### Select from resident indices

Use `WeightBlocks::select_resident` when a CUDA or Metal graph already
produced a dense UInt32 index buffer, for example from `top_k_indices`.
For IDs `[17, 3, 17, 4]`, only the count and `[3, 4, 17]` return to the host.
The ranks `[2, 0, 2, 1]` stay on the device. The original buffer remains
unchanged. Pass the compact weights and these ranks to the **same** graph.

```rust
use std::sync::Arc;
use tensor_engine_core::{BufferView, DType, TensorBatch, TensorDescriptor, TensorError};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, DeviceSession, TileIo, WeightBlocks};

// The graph declares x, bank and ids in that order and returns one product.
// x has shape [2, 1, 1, K], the bank [E, K, N] and ids [2, 2].
fn product<D: Device, S: TileIo>(
    device: &mut D, bank: &mut WeightBlocks<S>, ids: &D::Buffer,
    graph: &Graph, x: TensorBatch<'_>,
) -> Result<Vec<Arc<D::Buffer>>, TensorError> {
    // Four IDs. Allow 1 MiB for weights and nine UInt32 words for indices.
    let selection = bank.select_resident(device, ids, 4, 1 << 20, 36)?;
    let weights = TensorBatch {
        descriptor: selection.descriptor.clone(),
        data: selection.data(), rows: 1, is_constant: true,
    };
    let indices = TensorBatch {
        descriptor: TensorDescriptor::new(DType::UInt32, [2, 2]),
        data: BufferView::from_bytes(&[]), rows: 1, is_constant: false,
    };
    let inputs = [x, weights, indices];
    let types = inputs.each_ref().map(|t| t.descriptor.clone());
    let plan = graph.resolve(&types)?;
    let resident = [None, None, Some(Arc::clone(&selection.indices))];
    DeviceSession::new(device).execute_batch_resident(
        &plan, &inputs, &resident, &[], 1, 64 << 20,
    )
}
```

Resolve the consumer with the compact bank descriptor and the original
index shape. Flatten all rows when specifying the index count. For
`P` indices and `E` blocks, allow `4 * (P + min(P, E) + 1)` additional
device bytes during selection. Only the `4 * P` rank bytes remain
afterwards. Count these again in the next graph's input budget, without
adding the released scratch. Both P and E must fit in a nonzero UInt32.

The selection waits for the producer before starting host I/O.
`index_download_bytes` counts the logical readback including the count
word. Host cache hits avoid disk reads but still require weight uploads.
If the IDs already exist on the host, use `select` directly. Unsupported
devices reject resident compaction without copying all IDs to the CPU.

### Cache immutable blocks on device

Use `let mut cache = weights.on_device(&mut gpu, weight_budget)?;` when
successive products select overlapping blocks. The cache owns the source,
input identity and layout. Create a separate cache for each GPU and replace
it if the source changes. Use `select_resident` for one-off requests or
when reuse is unlikely.

1. Call `cache.select(&ids, count, staging_budget, workspace_budget)?` with
   resident UInt32 IDs on this device. The cache reserves space for
   `C = min(block_count, weight_budget / block_bytes)` whole blocks on the
   first successful fill. At least one slot and all distinct requested
   blocks must fit. Allow `4 * (count + 4 * C + 2)` device bytes for lookup
   including ranks, in addition to the bank and original inputs.
2. Bind the returned `bank` with its returned `descriptor` and `indices`
   with the original index shape. Execute through `cache.device()`. Only
   slots addressed by these indices belong to this selection. Repeated IDs
   share a slot. The physical order can change between selections.
3. Drop all bank handles when done. Readers can share hits. While any reader
   holds a handle, a fill or `clear()` returns `ResourceExhausted`. Finish
   pending work and release those handles before retrying.

Lookup protects requested hits, then assigns misses in circular slot order.
Only missing blocks need host staging. The source's own host cache budget is
separate. A directory upload and a count readback can occur even on a full
hit. Inspect `hits` and `misses` per distinct ID and the separate weight and
index byte counters. `allocated_bytes()` includes vacant slots and
`cached_bytes()` counts valid slots. A failed copy invalidates its target
slots before retry. Cancellation does not publish incomplete updates.
Use `clear()` to release the bank and retain the host cache.

### Pipeline weight requests

Use `DeviceWeightBlocks::pipeline` when a sequence of resident ID buffers
is ready and selections change between products. Supply an iterator of
`(&ids, count)` pairs. The source must implement `TileIo + Send`. Only the
local reader accesses storage. GPU work and callbacks run on the calling
thread.

```rust
use tensor_engine_core::TensorError;
use tensor_engine_runtime::{Device, DeviceWeightBlocks, ResidentWeights,
                            TileIo, WeightPipelineStats};

fn run<D: Device, S: TileIo + Send>(
    cache: &mut DeviceWeightBlocks<'_, S, D>,
    inputs: &[D::Buffer],
    mut product: impl FnMut(&mut D, ResidentWeights<D::Buffer>) -> Result<(), TensorError>,
) -> Result<WeightPipelineStats, TensorError> {
    // Eight slots, 512 IDs per input, up to 512 KiB of missing weights.
    let workspace = 4 * (2 * 512 + 4 * 8 + 2);
    cache.pipeline(inputs.iter().map(|ids| (ids, 512)), 512 * 1024,
                   workspace, &mut product)
}
```

The first selection runs synchronously. During each callback the reader can
stage one following selection. It starts only for a lookahead miss. The
pipeline waits for the callback and device completion before overwriting any
slot. Release the bank inside the callback. No second GPU bank is allocated.
For a sequence of full hits, ordinary `select` avoids lookahead overhead.

Budget one staging payload, the host cache, and the resident bank separately.
For up to `P` IDs per request and `C` slots, allow `4 * (2 * P + 4 * C + 2)`
bytes of device workspace. This includes two rank buffers. Input buffers,
product scratch and outputs are extra. Each request must fit individually.

A failed read stops the stream before its callback. A callback error drains
submitted work and joins the reader. Earlier callbacks can already have
published outputs. Track the last successful output and resume there with
the first unfinished request. Complete immutable blocks may remain cached.

`WeightPipelineStats::overlap` measures the portion of background staging
inside the preceding callback and device completion interval. Divide by
`staging` only when it is nonzero. This host measurement includes submission
and output handling. It cannot isolate simultaneous GPU kernel and DMA time.

### Partition oversized selections

Use `WeightBlocks::partition_resident` when the selected weights do not
fit as one bank but the input and output rows fit on the device. Each
resident UInt32 ID selects one block for one feature row. Input and output
row widths must be positive multiples of four bytes. The callback can
change the width. It must process rows independently and preserve their
order within each call.

For IDs `[7, 2, 7, 4]` and two slots, the first call uses blocks 2 and 4.
The second uses block 7 for **both** matching feature rows. Packing order
can vary on the GPU. The final resident output always has rows in the
original order. The host receives sorted distinct IDs and a count per
partition. Positions and local ranks stay on the GPU.

```rust
use std::sync::Arc;
use tensor_engine_core::TensorError;
use tensor_engine_runtime::{Device, PartitionBudget, PartitionStats,
                            TileIo, WeightBlocks, WeightPartition};

fn run<D: Device, S: TileIo>(
    source: &mut WeightBlocks<S>, gpu: &mut D,
    x: Arc<D::Buffer>, ids: &D::Buffer,
    product: impl FnMut(&mut D, WeightPartition<D::Buffer>)
        -> Result<Arc<D::Buffer>, TensorError>,
) -> Result<(Arc<D::Buffer>, PartitionStats), TensorError> {
    // 513 rows of 128 Float32 features, 128 Float32 outputs per row.
    // Four 128 by 128 Float32 matrices fit at once.
    let budget = PartitionBudget {
        device_weights: 256 * 1024,
        host_staging: 256 * 1024,
        device_workspace: 1024 * 1024,
    };
    source.partition_resident(gpu, x, ids, 513, 128 * 4, budget, product)
}
```

Bind the callback's `features`, `bank` and `indices` to the consumer.
Use `rows` and `descriptor` for the current partition. Return one dense
device buffer and release all partition inputs. The runtime drains each
call and checks the output size before publishing the final result.
Retry the request after an error. The host cache can retain complete reads.

The smaller of the two weight limits determines the number of whole
blocks per call. Device workspace covers compaction, ranks, positions,
packed features and partial outputs. A conservative bound allows for skew
in ID frequencies. Original inputs, final output, any host cache and
consumer-private scratch are separate. The reported device peak includes
original inputs and final output. For repeated selections that fit, prefer
the persistent cache. This one-shot path uploads each distinct weight once
per request. It skips packing and scatter when all requested weights fit.

### Choose a weight traffic policy

Use `DeviceWeightBlocks::execute_traffic` for a row-independent consumer
when storage, host staging and GPU memory have different costs. Bind the
source with `on_device` and keep that cache across requests. The consumer
uses the same inputs and output contract as `partition_resident`. Supply
one resident UInt32 ID per feature row.

| Policy | Work performed |
| --- | --- |
| `Auto` | Choose a feasible policy using measured costs and current cache contents. |
| `Full` | Read and upload the entire bank once. Both staging and weight budgets must fit the bank. |
| `Selected` | Read missing ranges through the host LRU, upload distinct blocks and partition if necessary. |
| `Regenerate` | Fill selected blocks with a caller-provided host function, then upload them. |
| `Retain` | Keep a GPU bank and patch misses. All distinct blocks must fit. Staging covers misses only. |

```rust
use std::sync::Arc;
use tensor_engine_core::TensorError;
use tensor_engine_runtime::{Device, DeviceWeightBlocks, TileIo, TrafficCosts,
    TrafficPolicy, TrafficStats, WeightPartition};

fn run<D: Device, S: TileIo>(
    cache: &mut DeviceWeightBlocks<'_, S, D>,
    features: Arc<D::Buffer>, ids: Arc<D::Buffer>, measured: TrafficCosts,
    product: impl FnMut(&mut D, WeightPartition<D::Buffer>)
        -> Result<Arc<D::Buffer>, TensorError>,
) -> Result<(Arc<D::Buffer>, TrafficStats), TensorError> {
    // 257 rows, 128 Float32 output values per row. No generator available.
    cache.execute_traffic(features, ids, 257, 128 * 4, 512 * 1024, 1 << 20,
                          TrafficPolicy::Auto, measured, None, product)
}
```

Calibrate `TrafficCosts` independently for each storage source, device,
block size and product shape. Measure median time in nanoseconds for
one and several consecutive blocks. Use the slope as the per-block
cost and the nonnegative intercept as the startup cost for reads and
uploads separately. Measure directory lookup, ID compaction, an extra
product and block generation separately. Pass `None` when regeneration
is unavailable. A generator must reproduce the exact immutable bytes
for the requested block or return an error.

The planner prices the current request. It favors retention on ties.
On a populated bank it can finish the decision after lookup if filling
misses costs no more than a lower bound for compacting and uploading a
fresh bank. Only retention preserves the device cache. Other policies
release it before materializing their weights. Release outstanding
bank handles first. A fixed mode returns an error if it cannot run.

Inspect `TrafficStats::policy`, `device_hits`, `regenerated` and
`execution`. The estimate covers variable work at the decision point.
It excludes completed planning work and the common product. For transfer
bytes, sum `index_upload_bytes`, `execution.index_download_bytes` and
`execution.weight_upload_bytes`. Add output downloads separately if
needed. The weight budget excludes features, final output, transient
workspace and consumer scratch.

### Reductions across tile boundaries

Both streaming entry points can split a `reduce_sum` across the partition
for all ten plain types. They use the same merge for terminal outputs
and interior summaries. Each logical row and output lane has its own
accumulator. The original output type is restored before any consumer
reads a completed sum.

* Integer tiles export a two-word signed partial. The host adds these in
  Int128 and saturates once. Even UInt64 sums fit because addressable
  buffers contain fewer than 2⁶¹ eight-byte elements.
* Float32 tiles export a Float64 sum from CPU and CUDA, or a compensated
  Float32 pair and a power-of-two scale from Metal. The host merges in
  Float64 and rounds once to Float32. The internal buffer uses two UInt64
  planes, 16 bytes per lane on every backend. Its second plane holds zero
  for a Float64 partial or the scale bits for a compensated pair.
* Float64 sums retain Float64 partials. Metal uses software binary64 for the tile sums.
  Minimum, maximum and product keep their previous floating-point merge.
  Floating-point order can still affect results, including overflow and
  underflow. Widening does not guarantee bitwise equality across all splits.

The planner charges partials and accumulators to the host budget.

A final vector softmax writes shifted exponentials to the caller's
output. The planner also exports a maximum and shifted sum for each
tile. The runtime updates a running maximum and rescales the existing
and incoming sums to that maximum before adding them. After the last
tile it scales the output ranges in place, storing one maximum per tile.
The finite floor for a tile maximum lets a tile containing only negative
infinities contribute zero when another tile has finite values.

For direct last-axis operations on a single varying input, the runtime
can reinterpret higher ranks as batches of contiguous vectors. A final
reduction can coexist with ordinary outputs.

### Consumers of global results

If independent tiling cannot fit a row, `execute_streaming` can cut the
graph at an interior reduction. It merges all partials before
the next pass. The completed result becomes a read-only input shared by
tiles of this logical row. A new row starts with fresh summaries. Original
input positions and weight keys are preserved. The runtime never gives
a generated summary a persistent content key.

For an interior vector softmax, one pass computes the global maximum
and a second sums the shifted exponentials. The consumer pass recomputes
the shifted exponentials and scales them by the reciprocal of that sum.
This trades extra input reads and computation for bounded intermediate
storage. A single-input chain of last-axis operations and elementwise
consumers can also run one contiguous line at a time.

When a softmax vector multiplies a same-type, two-dimensional shared
matrix input used only by that product, the planner pairs each probability
tile with the matching matrix rows and reduces the weighted rows. Other
matrix layouts can still require ordinary execution. As with terminal
reductions, the accumulation order can change rounding.

`StreamStats::summary_passes` counts completed interior summaries across
rows. The tile count includes all passes and the final graph. Memory
must accommodate the summaries on the host and each pass can recompute
its upstream graph. Unsupported layouts still use existing placement
and may materialize intermediates.

## Reuse plans with dynamic indices

Pass changing IDs and scores as ordinary tensor inputs. A resident pipeline
can reuse inferred shapes and slice extents when the graph and descriptors
match. It still checks index bounds and binds current buffers on each call.
An out-of-range index can surface at `finish()` on asynchronous devices.
Discard the pending results on error.

With `with_batch_stages()`, structurally equivalent submissions across
model IDs may share a shape-specific program. The weights stay keyed by
model ID. Input roles, output order, scalar bits, batching limits and
workspace decisions must remain compatible. Region replay keeps separate
programs per ID to avoid sharing captured bindings across models.

Use `resolution_hits()` to count shape inference reuse. For structural
plans, compute the hit rate from `plan_stats().hits` divided by the sum
of hits and misses when that sum is positive. Standalone scans skip
this lookup. A structural hit does not imply a CUDA Graph replay.
