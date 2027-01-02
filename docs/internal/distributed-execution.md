# Archived experiment in distributed tensor execution

**Retired.** This proposal was never the ClickHouse integration contract.
ClickHouse and TE run in one binary and TE uses only local devices.
The [roadmap](roadmap.md#v070-priorities) defines the current scope.
The original proposal below is retained to interpret the SSH experiments.
Its proposed remote scheduling and recovery steps are out of scope.

## Who coordinates a query?

The proposal assumed that the application would choose a coordinator.
The coordinator would call a TE planner with the computation,
data locations and a snapshot of eligible resources. The planner returns
a partitioned plan. The initiator admits and dispatches work through its
own executor. Each worker calls TE locally and can use several devices.
A different query can have a different coordinator.

TE needs no RPC server, membership protocol or leader election. A
standalone application can use the same planner with an in-process queue.
The host can also reject a proposed assignment and request a new plan.

```mermaid
flowchart TB
    Q["Query initiator"] -->|"Graph, snapshots, policies"| P["TE planner"]
    P -->|"Stages, partitions, exchanges"| Q
    Q -->|"Dispatch"| A["Worker A"]
    Q -->|"Dispatch"| B["Worker B"]
    A --> LA["Local TE planner"]
    B --> LB["Local TE planner"]
    LA --> A1["CPU and CUDA devices"]
    LB --> B1["CPU and Metal device"]
    A <-->|"Partition data via host transport"| B
    A -->|"Progress and capacity"| Q
    B -->|"Progress and capacity"| Q
```

| Decision | Application or transport | TE |
| --- | --- | --- |
| Data access | Pin input snapshots, locate replicas and authorize reads | Describe required ranges, layout and read order |
| Planning | Supply live workers, quotas, priority and allowed routes | Propose partitions, locality, exchange patterns and merge operations |
| Execution | Dispatch attempts and provide transport and cancellation | Reserve local capacity, select kernels and schedule transfers |
| Recovery | Detect loss, fence attempts, persist checkpoints and commit outputs | Identify replayable work, restore compatible state and replan remaining work |

Control messages go through the initiator. Bulk data can move directly
between workers if the host offers that route. If a route requires host
staging, include both copies and their buffers in the plan. A worker may
change local placement only while preserving the agreed outputs, order,
numerical policy, resource limits and exchange schedule.

## Two graphs and a plan

The **computation graph** describes logical values, types, shapes, layouts,
dependencies, state, observations and legal split axes. The **resource
graph** describes where each part can run. A plan maps tiles to resources
and makes every cross-partition dependency explicit.

| Planner input | Required information |
| --- | --- |
| Resource identity | Worker ID, worker incarnation, local device ID and backend. Device zero on two hosts denotes two resources. |
| Capabilities | Operator, dtype, encoding, shape and stride limits, arithmetic and accumulator precision, determinism, required fallback |
| Memory | Physical pool identity, capacity, hard budget, reservations, live bytes, evictable bytes and cached block versions |
| Directed links | Endpoints, latency, sustained bandwidth by size, supported transfer methods and shared contention domains |
| Performance | Timings by operation, shape, layout, precision and backend, including cold preparation, synchronization and warm reuse |
| Dynamic state | Snapshot generation and age, eligible workers, queue delay, in-flight work, checkpoint and input locations |

Keep capability and speed separate. The [feature matrix](../feature-matrix.md)
distinguishes hardware evidence from simulator results. Metal can perform
some Float64 products in software. A CUDA implementation of the same
product has a different cost. Validate actual placement before assigning
a GPU-only task. A CPU fallback consumes CPU capacity. On unified memory
charge a shared allocation once to its physical pool. Do not add the CPU
and GPU views of available RAM together.

### Placement and admission

1. Remove unavailable resources and reject incompatible kernels, layouts,
   precision policies and routes. Always consider a local-only plan.
2. Estimate finish time from queue readiness, source reads, state restore,
   transfers, computation, synchronization and output delivery. For a
   transfer use startup latency plus bytes divided by measured bandwidth.
   Schedule these operations along dependencies. Overlapping independent
   work can reduce the critical path, while shared links can serialize it.
3. Compare partition sizes and assignments by predicted completion of the
   last required output. Splitting proportional to throughput is a starting
   point only for independent, equally costly tiles with similar data access.
   A remote device can receive zero work.
4. Reserve capacity before starting. A snapshot is advisory. On rejection,
   release partial reservations and refresh the affected placement. Avoid
   holding one resource indefinitely while waiting for another. Feed actual
   timings and queue delays into subsequent decisions.

A reservation needs a generation and expiry. Expiry fences new submissions.
In-flight buffers remain charged until a completion event or device teardown
makes reuse safe. A disconnected worker must not publish stale results.

## A 1 PB query with a 4 GB GPU budget

Suppose ClickHouse scans a 1 PB table on a host with 128 GB RAM and a
16 GB GPU. The query may use 4 GB on that GPU. For independent rows the
planner needs a range iterator and a bounded window of tasks. Materializing
a task list or output column for the entire table would defeat streaming.

ClickHouse should prune columns and filter first. For a cheap expression
such as a scaled sum, compare a CPU-only plan before scheduling transfers.
For an expensive projection followed by a sum, keep weights resident and
return partial sums if the numerical contract permits it. If the full
output is requested, stream it to a sink at the rate the sink can accept.

```mermaid
flowchart LR
    S["Snapshot source"] --> R["Read and stage"]
    R --> X["Upload"]
    X --> K["Compute"]
    K --> D["Download or exchange"]
    D --> W["Commit range"]
    W -. "Return credits" .-> R
```

Bound each pool independently. For example, if 1 GB of the 4 GB allowance
is pinned by weights and each in-flight tile needs 750 MB including its
input, output and scratch, at most four tiles fit before other reservations.
A separate host staging or sink limit may reduce that count. Reserve space
for downstream progress before admitting upstream work. If storage is
slow, prefetch within the limit. If compute or the sink is slow, stop
issuing reads. Measure bytes and wait time at every boundary.

### What can be partitioned?

| Computation | Local work | Required exchange or recovery unit |
| --- | --- | --- |
| Independent rows | Evaluate ranges | Deliver each output range once in logical order when required |
| Matrix product | Split output rows or columns | Make the corresponding operand ranges available |
| K-split product | Produce partial sums | Merge by output tile and K range in the chosen accumulator precision before bias or activation |
| Average | Produce sum and count | Merge both statistics, then divide once |
| Softmax | Compute a stable maximum and scaled exponential sum | Merge statistics, then replay or read staged input to emit probabilities |
| Attention | Compute partial normalized statistics over KV ranges | Merge maxima, denominators and weighted values with explicit empty-mask handling |
| Stencil | Advance an interior tile | Exchange halos from the same time step before advancing boundaries |
| Scan | Consume ordered inputs with carry state | Resume at a compatible state boundary |
| Indexed product | Compact routes, fetch blocks and compute products | Preserve the inverse mapping, repeated IDs and source version |

A one-pass source cannot support a second pass unless the input is
spooled or reproducible. Reject an infeasible plan before consuming it.
A single oversized row requires an operator-specific split. Merely reducing
the ClickHouse batch size cannot solve that case.

## Heterogeneous execution and numerical policy

The [M4 Pro and black experiment](../../benchmarks/granite/history/hybrid/README.md)
distributed 10,778 routes to CUDA and 10,982 to Metal. CUDA alone took
37.7 ms. The split took 5.35 s including 288 synchronous exchanges and
replay recording. This was a correctness experiment. It cannot predict
scaling on a different network. Compare independent batches, partitioned
layers and local execution before choosing a split.

The same experiment matched 19 of 20 greedy predictions. The first rounding
differences arose in layer-zero projections. A one-ULP change in a Down
result could flip a token. Define the replay contract before moving a task.

- **Strict** requires a verified reproducible kernel, math mode and merge
  order. Reject migration if the destination cannot meet the contract.
- **Compatible** permits explicitly validated error bounds and specifies
  what happens at observable decisions such as TopK ties or token selection.
- **Performance** allows only the caller's approved precision and algorithm
  choices. Output types, overflow semantics and index validity still apply.

## Recovery after a lost worker

Separate a logical result key (execution, stage, output range and input
snapshot) from an attempt (generation, attempt number and worker).
The application stores the authoritative commit record. TE can describe
which inputs, partials and state a replacement needs.

1. Fence the failed attempt. Query the commit record before resubmitting.
   A lost acknowledgement after committing a partial sum must not add it twice.
2. Refresh worker availability, queue times, memory reservations, replica
   locations and checkpoints. Discard results that lived only on the lost
   device. Recompute dependencies back to the nearest valid source.
3. Compare restoring, recomputing and repartitioning. If the original GPU
   had 80 GB and the surviving GPU has 16 GB, split unfinished ranges where
   legal. Atomically supersede the parent range before committing child ranges.
   Never accept both parent and child contributions.
4. Publish staged results only through a conditional commit for the active
   generation. For a broken collective, fence and restart the affected
   communication group from a consistent stage boundary.

A checkpoint records source versions, graph and format versions, logical
ranges, state tensors, numerical policy and committed progress. Store
portable data rather than device pointers. A local spill can survive
eviction but may disappear with the machine. The host must choose storage
that survives the intended failures. Without a durable commit ledger or
idempotent sink, expose the weaker delivery semantics to the caller.

## Implementation sequence and evidence

Start from [device budgets](../../tensor-engine-runtime/src/budgets.rs),
[streaming execution](../../tensor-engine-runtime/src/device/stream.rs),
[placement costs](../../tensor-engine-runtime/docs/memory-management.md#cost-based-placement)
and [resident weight selection](../../benchmarks/performance/resident-weight-blocks/README.md).
Keep the existing single-device path as the control.

| Milestone | Acceptance experiment |
| --- | --- |
| Resource graph | Model CPU-only, shared-memory Metal, discrete CUDA and two multi-GPU hosts. Reject duplicate IDs, impossible routes and double-counted capacity. |
| Tasks, source and sink | Run a generated large logical address space with fixed memory limits and slow producers or consumers. Measure actual disk throughput separately. |
| Partition planner | Compare single-process logical workers against unsplit CPU results, including uneven tiles, boundaries and ordered reductions. |
| Placement and reservations | Compare small plans with exhaustive search. Inject stale snapshots, competing reservations and device loss. |
| Recovery and exchange | Inject short reads, lost acknowledgements, late replies and worker death. Verify committed ranges, output hashes, peak memory and released resources. |
| Host integration | Test a host-provided transport between machines. Report real hardware, actual kernels, exchange bytes, synchronization time and local-only controls. |

The runtime now exposes resource snapshots, ordered streaming and
per-task partition plans. The [three-host fixture](../../benchmarks/performance/partition-exchange/README.md)
uses explicit placements and host-owned SSH pipes. The
[measured planner](../../benchmarks/performance/placement-reservations/README.md)
selects contiguous shares and admits them under one host authority.
The experiments stopped there.
