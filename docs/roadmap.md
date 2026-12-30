# Roadmap

The next milestone is to execute a graph across CPU and GPU even when
one matrix exceeds device memory. Today the runtime can move live values
between the CPU and one device. An operation that cannot fit runs on the
CPU. The [backend guide](backends.md) lists supported operations and types.

## Progress against the original review

Of the 19 items in the review, nine are implemented, six have a prototype
or partial coverage and four remain open. Counts give every item
equal weight and do not estimate engineering effort. Numbers below refer
to actual GitHub pull requests. Future work has no assigned PR or date.

| Item | Priority | Status | Evidence or remaining scope |
| --- | :---: | --- | --- |
| General CUDA graph execution | S | Implemented | #77 [Float32 graph replay](../benchmarks/performance/README.md#replaying-a-general-cuda-tensor-graph) |
| Common storage ownership and lifetimes | S | Implemented | #78 [Shared storage plan](../benchmarks/performance/README.md#shared-storage-planning-for-cuda-replay) |
| Persistent buffer plan | S | Implemented | #79 [CUDA Graph bindings](../benchmarks/performance/README.md#persistent-buffer-bindings-for-cuda-graphs) |
| CPU, GPU, transfer and synchronization costs | S | Implemented | #81 [Calibration](../benchmarks/performance/README.md#operator-costs-for-device-placement) |
| Cost-based device placement | S | Implemented | #82, #85 [Opt-in placement for calibrated shapes](../tensor-engine-runtime/docs/memory-management.md#cost-based-placement) |
| Automatic fusion across logical rows | A | Implemented | #94 [CUDA expressions and reductions](../benchmarks/performance/README.md#multi-row-expression-fusion) |
| General MatMul epilogues | A | Implemented | #106 [Float32 bias with sigmoid, SiLU or square](../benchmarks/performance/README.md#cuda-matmul-epilogues) |
| Asynchronous transfers and prefetch | S | Partial | #75–77 overlap batches. Schedule prefetch for arbitrary dependencies |
| Concurrent CPU and GPU scheduling | S | Partial | #120 [Independent branches](../benchmarks/performance/README.md#independent-cpu-and-gpu-branches) and #121 [eviction-aware scheduling](../benchmarks/performance/README.md#branch-scheduling-under-memory-pressure). Next, model critical paths |
| Products exceeding GPU capacity | S | Partial | #20 streams column tiles in the [test harness](../benchmarks/performance/README.md#test-matrix). Automate tiling in the runtime |
| CPU and GPU sharing one MatMul | A | Partial | #20 measures fixed row splits. Choose splits at runtime |
| Memory budget and resource management | S | Implemented | #85, #90–93 [Pressure simulation](../benchmarks/performance/README.md#placement-under-gpu-memory-pressure) and [idle weight management](../benchmarks/cuda-budget/README.md#weight-frequency) |
| End-to-end ClickHouse benchmarks | S | Implemented | #80, #89 [Concurrent queries](../benchmarks/performance/README.md#concurrent-clickhouse-tensor-queries) and [inference](../benchmarks/performance/clickhouse_llm/README.md) |
| Scheduling concurrent queries | S | Open | Admission, cancellation and GPU queues |
| Sharing weights between models and requests | A | Partial | #90–93 share capacity. Model IDs still partition cached inputs |
| General execution infrastructure in Granite | A | Partial | #22, #57–58 use device sessions and common products. Evaluate general replay with model-specific kernels |
| Paged KV cache | A | Open | The [resident cache](../tensor-engine-llm/README.md#resident-kv-and-cuda-attention) needs page allocation and reclamation |
| Continuous batching | A | Open | Admit and retire sequences while decoding |
| Multi-GPU and expert parallelism | B | Open | Measure communication and load balance across devices |

## Next milestones

1. **Fusion.** [Measured whole-graph selection](../benchmarks/performance/README.md#cost-based-fusion)
   now compares CPU, separate CUDA kernels and fused CUDA kernels for
   calibrated single-output graphs. The largest gains came from avoiding
   transfers on small inputs. [Paired trials](../benchmarks/performance/README.md#fusion-under-measurement-variability)
   check that switching GPU plans gives a consistent gain.
   [Interleaved CPU and GPU measurements](../benchmarks/performance/README.md#placement-under-measurement-variability)
   check placement stability with warm and missing weights.
   [Per-region fusion](../benchmarks/performance/README.md#fusion-in-branched-graphs)
   can change individual projections in fork and join graphs while
   retaining shared intermediates. [Automatic discovery and prepared
   plans](../benchmarks/performance/README.md#automatic-fusion-discovery-and-plan-reuse)
   move selection and liveness analysis out of repeated calls.
   [Short CUDA transfers](../benchmarks/performance/README.md#short-graph-transfers)
   reduced eight-row join latency. [Extending the bound to 16 KiB](../benchmarks/performance/README.md#sixteen-kib-graph-transfers)
   reduced the 64-row join tail. [Pinned readback](../benchmarks/performance/README.md#medium-cuda-graph-downloads)
   reduces the delay between medium output transfers.
   [Pageable reads and short Softmax lines](../benchmarks/performance/README.md#wide-input-join)
   reduce latency variation on the 512×128 join.
   [Chunked downloads](../benchmarks/performance/README.md#overlapping-large-graph-downloads)
   overlap DMA and CPU copies for 512 KiB through 1 MiB.
   [Comparison with #111](../benchmarks/performance/README.md#comparison-with-111)
   covers the original placement suite and later fork/join graphs.
   Track one-row CPU overhead at matched weight offsets. Next, investigate joint
   placement across region boundaries under memory pressure.
2. **CPU and GPU cooperation.** The opt-in [branch scheduler](../tensor-engine-runtime/docs/memory-management.md#independent-branches)
   submits ready device work before independent CPU work and delays
   CPU reads of device results. Under pressure it compares live buffers,
   evictions and transfers across topological orders. Next, price the critical path including
   transfer dependencies, then prefetch inputs with explicit completion
   events. Compare against the same placements in graph order.
3. **Oversized tensors.** Choose tile sizes within the budget including
   workspace and staging. Double-buffer transfers, distribute tiles based
   on observed throughput, then verify results and peak memory on products
   larger than physical VRAM.
4. **Multiple devices.** Define allocation ownership and scheduling across
   a device pool. For distributed attention compare partitioned and complete
   KV caches at the same precision. Test uneven and fully masked partitions,
   cancellation and retries. Record communication per token, peak bytes
   per device and latency as context grows.

Application-specific tuning and query scheduling are deferred while the
general runtime advances. Keep [Granite](../benchmarks/granite/README.md)
as a stress test with separate prefill and decode results. Keep specialized
kernels in [tensor-engine-llm](../tensor-engine-llm/README.md) and retain
the portable graph for correctness comparisons.

## Measurement criteria

Use [the release matrix](../benchmarks/performance/README.md) and the
[budget sweep](../benchmarks/cuda-budget/README.md) to compare CPU-only,
constrained and fully resident execution. Vary batch and tensor shape
independently. Check output order, shapes, rounding error and non-finite
values against CPU results. Record transfer counts and bytes, wait time,
logical peak memory and elapsed time separately.

The [residency](../benchmarks/cuda-budget/README.md#weight-residency),
[competing models](../benchmarks/cuda-budget/README.md#competing-models),
[partial eviction](../benchmarks/cuda-budget/README.md#weight-eviction)
and [pricing](../benchmarks/cuda-budget/README.md#weight-pricing)
experiments provide baselines for longer traces and host overhead studies.
