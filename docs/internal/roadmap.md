# Roadmap

The goal is one execution plan for a graph that spans the CPU and one or
more locally attached GPUs, even when a single tensor exceeds a device
budget. Today one session can move live values, schedule independent
branches and optionally
[tile floating-point and integer products](../../tensor-engine-runtime/docs/memory-management.md#tiled-matrix-products).
The [backend guide](../backends.md) lists supported operations and types.

Track implementation and verification in the [backend feature matrix](../feature-matrix.md).
Review all four columns when changing a backend. Follow the
[maintenance checks](writing.md#backend-feature-matrix) before marking a path verified.

## Runtime integration

Keep v0.7.0 publication deferred. Make the synchronous C ABI and Rust
entry points use a common plan. A caller supplies a graph, inputs,
resource limits and precision requirements. Keep inter-host scheduling
in ClickHouse. The engine manages local CPUs, storage and attached GPUs.
Use measured application costs to prioritize further kernel work.

| Priority | Status | Work | Acceptance criteria |
| --- | --- | --- | --- |
| S | [Measured](../../benchmarks/performance/concurrent-api/README.md) | Establish C ABI and ClickHouse concurrency baselines | Match the graph and check every response, graph lock, throughput, p95, GPU busy time and peak process memory at 1–32 clients. |
| S | [Implemented on CUDA](../../benchmarks/performance/concurrent-api/queue.md) | Integrate QueryQueue into the C ABI | Synchronous host graph calls lease one of two CUDA streams. Verify wait, cancellation, retry and memory against the serial baseline. |
| S | [Implemented on CUDA](../../benchmarks/performance/concurrent-api/shared.md) | Share immutable weights and reservations across streams | Retain one allocation per keyed descriptor in the local context. Charge cached allocations and active reservations to the same queue budget. Fence active readers before eviction. |
| S | [Implemented on CUDA](../../benchmarks/performance/concurrent-api/planner.md) | Use the common placement planner from the C ABI | Load a calibration for the host and selected GPU. Verify actual placement and transfers on large and small calls. Keep uncalibrated graphs on the ordinary capacity-based path. |
| S | [Implemented on CUDA](../../benchmarks/performance/concurrent-api/strategies.md) | Select tiling, streaming, fusion and replay jointly | Compare measured host-call policies at matched graph, rows, budget and shared-input residency. Include admission delay, setup, reuse and peak working storage. |
| S | [Implemented for host outputs](../../benchmarks/performance/numerical-policies/README.md) | Enforce numerical policies across plans | Select the same-host CPU reference, enforce a caller-owned error bound, or explicitly use the selected fast plan. Compare placement, tiling, fusion and the known #263 exceptions separately. |
| S | [Measured on CPU and CUDA](../../benchmarks/stress/full-model-storage/README.md) | Run a full model beyond RAM | Run the full Qwen4 text trunk from a packed checkpoint larger than black’s RAM and VRAM. Record selected expert reads, short-context state, predictions, peak memory and cancellation. |
| A | [Measured on black](../../benchmarks/performance/coordinated-caches/README.md) | Coordinate caches across models and queries | Keep per-session host weight caches as the default and let queries opt into a common byte budget. Measure hit rate, fairness, rereads and p95 under competing working sets and concurrent full-model inference. |
| A | [Implemented on CUDA](../../benchmarks/performance/c-continuous-batch/README.md) | Expose continuous batching through C | The LLM C ABI exposes Granite admission, iteration, cancellation and KV page statistics. Mixed prompts match the direct Rust batch. At eight slots, throughput rises 1.91× over independent generation and request p95 rises from 45.35 to 178.84 ms. |
| A | [Implemented on Metal](../../benchmarks/performance/k-panel-accumulation/README.md) | Accumulate Metal K panels on device | Keep Float32, software Float64 and Int8 or Q8_0 products resident through the final K panel. Verified placement, precision, traffic and wall time against host merging and the CPU reference on Metal and CUDA. |
| A | Deferred | Validate multiple local physical GPUs | Require two devices on one host. Check peer copies, reservations, placement and scaling. |
| A | Deferred | Validate ROCm on AMD hardware | Separate simulator evidence from hardware correctness and performance. |

## Prior runtime work

| Priority | Status | Work | Verification |
| --- | --- | --- | --- |
| S | [Implemented](validation.md#shared-input-matrix-products) | Combine matrix products sharing an input | Compare packing and output traffic with repeated input reads. Reuse adjacent weight slices. Verified both operand orders and budget fallback on Metal and CUDA. [CUDA measurements](../../benchmarks/performance/shared-input-products/README.md) show a 17.81% slowdown for separate right weights at K=128 and 256 positions. Keep batching opt-in. |
| S | [Implemented](../../benchmarks/performance/shared-input-products/README.md#dispatch-aware-selection) | Account for packing and output materialization when combining products | CUDA prices extra launches using measured map spacing. The former +17.81% case now stays independent (0.00% paired change). Seven other cases retained batching. Revalidate the calibration on other GPU families. |
| S | [Implemented](validation.md#qwen4-shared-projections) | Apply shared-input batching to Qwen4 resident graphs | Cache ordered weight banks, preserve plans across equivalent memory budgets and check predictions against #263 on Metal and CUDA. |
| S | [Implemented](../../benchmarks/stress/qwen-routing/README.md) | Keep Qwen4 prefill routing on device | Two grouped products per Wide prompt on Metal and CUDA. Verify route order and only 17 token IDs downloaded per sequence. Track cold layout conversion and Metal decode variability. |
| S | [Implemented](../../benchmarks/stress/qwen-plans/README.md) | Reuse plans with dynamic indices | Bind current indices and model weights to cached shape and execution plans. Metal and CUDA checked repeated IDs, changed shapes, out-of-range IDs, retry and Qwen4 predictions against #266. |
| S | [Implemented](../../benchmarks/stress/qwen-replay/README.md) | Reduce CUDA Graph argument updates and replay overhead | Stable allocation order cut Qwen4 Wide node updates by 96–98% on CUDA. Paired throughput rose 0.38–1.10% with identical predictions and replay counts. |
| S | [Implemented](../../benchmarks/stress/qwen-sums/README.md) | Accelerate fused ReduceSum expressions | CUDA executes three short gated sums in registers. On Qwen4 Wide at 128 tokens with BF16 and PTX, short sums took 51% less GPU time in prefill and 52% less in decode. Paired throughput rose 4.61% and 3.68%. |
| S | [Implemented](../../benchmarks/stress/qwen-grouped/README.md) | Reuse input values across grouped matrix product columns | Vector loads cut CUDA grouped_rows_f32 time from 188.32 to 120.83 µs at 128 tokens with BF16 cache and PTX. All 9,792 predictions matched #269. Decode uses a different path. |
| S | [Implemented](../../benchmarks/stress/qwen-scan/README.md) | Accelerate rank-one scan state access | Verified ordered projections and final state for explicit and automatically recognized scans. At 128 tokens on Qwen4 Wide with BF16 cache and PTX, CUDA scan time fell 29% in prefill and 57% in decode. |

## v0.7.0 priorities

Install ClickHouse with TE linked into the same binary on each machine.
ClickHouse distributes query work between machines. Each TE instance
schedules only its own CPU and locally attached GPUs. Local multi-GPU
scheduling remains in scope, including data locality, transfer costs,
per-device reservations and replanning when a device becomes unavailable.

```mermaid
flowchart TB
    subgraph A["Machine A"]
        CA["ClickHouse with TE"] --> A0["Local GPU 0"]
        CA --> A1["Local GPU 1"]
    end
    subgraph B["Machine B"]
        CB["ClickHouse with TE"] --> B0["Local GPU 0"]
        CB --> B1["Local GPU 1"]
    end
    CA <-->|"ClickHouse query and result traffic"| CB
```

The diagram shows the scheduling boundary. The current ClickHouse CUDA
adapter selects device 0. The [local placement test](../../tensor-engine-runtime/tests/placement_reservations.rs)
models two GPUs on one worker with separate pools and host-device links.
Verify execution on two physical GPUs in one machine when available.

The original v0.7.0 implementation list is complete. Publication
is deferred and runtime development continues. The [#263 validation](validation.md#v070-release-candidate)
found no new numerical differences against v0.6.0. Keep the two known
exceptions visible in release notes. Hardware-dependent checks remain
separate from the four-workload comparison.

A reviewer attributed 39% of Qwen4 prefill and 41% of decode kernel time
to expressions at `2008000`. Direct PTX reduced wind tunnel time by 21.8%
but had little effect on Wide throughput. Measure projections sharing an
input, device-side expert grouping and replay argument binding separately
before attributing more wall time to interpretation. Keep NVRTC out of
the process due to the ClickHouse startup failure recorded in `f128e61`.

### Execution foundations

| Priority | Status | Deliverable | Acceptance check |
| --- | --- | --- | --- |
| S | [Implemented in #247](../../benchmarks/performance/resource-graph/README.md) | Resource graph | Describe local devices, shared physical pools and transfer paths. Separate capabilities from measured costs and availability. |
| S | [Implemented in #248](../../benchmarks/performance/logical-stream/README.md) | Logical tasks and streaming sources and sinks | Give output ranges stable identities across retries. Bound in-flight work under both source and sink stalls. |
| S | [Implemented in #249](../../benchmarks/performance/partition-exchange/README.md) | Partition and exchange planning | Derive row, halo and MatMul dependencies and merge partials in logical order. |
| S | [Implemented in #250](../../benchmarks/performance/placement-reservations/README.md) | Placement and reservations | Use compute and transfer costs, available capacity and atomic reservations within one process. |

The multi-host SSH fixtures in #249 and #250 are historical experiments.
They do not describe the ClickHouse integration. Future comparisons on
Mac, black and vostro should run independently on each machine.

### Indexed storage and operator work

Use the storage path to test each new execution contract. Preserve row order,
duplicates and cancellation semantics. Keep the portable graph as the
correctness reference. Follow the [shared protocol](#validation-protocol)
and pin black to a P-core.

| Priority | Status | Deliverable | Acceptance check |
| --- | --- | --- | --- |
| S | [Implemented in #246](../../benchmarks/performance/resident-weight-blocks/README.md) | Select stored weights from resident IDs | Return only distinct IDs to the host. Reuse the device inverse map, coalesce reads and compare cold, warm and failed requests with the host route. |
| S | [Implemented](../../benchmarks/performance/device-weight-blocks/README.md) | Cache immutable blocks on device | Key entries by source, layout and block. Return only device misses to the host. Verify zero warm weight uploads, eviction, overlapping users and release on cancellation. |
| S | [Implemented](../../benchmarks/performance/weight-block-pipeline/README.md) | Pipeline storage, staging and GPU execution | Overlap bounded reads and staging with products and output downloads. Weight uploads serialize with users of the same bank. Check ordering, backpressure, short reads and safe buffer reuse. |
| S | [Implemented](../../benchmarks/performance/partition-selections/README.md) | Partition oversized selections | Stream distinct weights once and restore repeated rows on device. Verified on a 1 TiB sparse source with bounded staging and device weights. The selected payload exceeded the configured budgets, not physical RAM or VRAM. |
| S | [Implemented](../../benchmarks/performance/weight-traffic/README.md) | Plan traffic across storage, host and GPU | Price full reads, selected ranges, regeneration and retention per request. Compared with exhaustive cold-device cases and fixed policies on three GPUs. The predicted winner can differ from minimum elapsed time, especially on full replacement. |
| A | [Implemented in #256](../../benchmarks/performance/strided-reductions/README.md) | Extend strided consumers | Read Float32 slices and permutations in four reductions. Check aliases, returned views and materializations. |
| A | [Implemented in #257](../../benchmarks/stress/ptx/README.md) | Specialize repeated expression plans | Opt-in CUDA driver PTX generation, bounded module reuse, Float64 sum accumulation and fallback. Compare Qwen4 and wind tunnel results, compilation and warm timing. |
| A | [Implemented in #258](../../benchmarks/stress/submissions/README.md) | Fuse across graph submissions | Join explicitly linked graphs before dispatch. Preserve retained outputs, separate updates and observations, and pair eligible loop steps. Count actual launches in Qwen4 and wind. |
| A | [Implemented in #259](../../benchmarks/stress/multi-row-stencils/README.md) | Fuse multi-row stencils | Independent row-local fields and index maps, checked periodic neighbors and immutable source grids. Verified 5 → 1 CUDA launches and four fewer grid allocations. |
| A | [Implemented in #260](../../benchmarks/stress/sparse-products/README.md) | Sparse CSR and COO operations | Float32 sparse × dense products on CPU, CUDA and Metal. Checked empty rows, unsorted entries, duplicate policies and dense agreement across 20 shape and density combinations. |
| A | [Implemented in #261](../../benchmarks/stress/native-half/README.md) | Native Float16 and BFloat16 computation | Explicit resident Add, Sub, Mul and MatMul on CUDA and Metal. Verified rounded products, native or Float32 sums, overflow and placement. M4 Pro flushes BFloat16 subnormals. |
| A | [Implemented in #262](../../benchmarks/stress/async-observation/README.md) | Asynchronous observation points | CUDA and Metal resident chains validate a selected output while later work is queued. Verified rejection, cancellation, release and retry from immutable inputs. |

AMD hardware and same-host CUDA peer transfers stay on hold. Continue
tracking simulator and physical hardware evidence separately.

### v0.7.0 release review (#263)

| Area | Status | Evidence and next action |
| --- | --- | --- |
| Four workloads | Verified | [Mac and black results](../../benchmarks/stress/v0.7.0/README.md) cover CPU, Metal and CUDA. GPU simulation stages ran without CPU fallback. All recorded memory and transfer counters match v0.6.0. |
| Numerical accuracy | Known exceptions | All 312 short checks pass. Keep the strict long check red for 48 unchanged weather discrepancies. Disclose Granite 128 CUDA differences at token positions 11 and 110. |
| Timing | Rechecked | [Lower-load rerun](../../benchmarks/stress/v0.7.0/idle/README.md) on black. CPU long wind and weather within 2.4% of #244. CUDA Qwen4 128 paired elapsed times within 0.2%. Monitor sibling activity and swapping in future releases. |
| Publication | On hold | Keep #263 as a validation baseline. Recheck the eventual release candidate before changing versions or publishing. |

## v0.6.0 priorities

Use **Granite, Qwen4, the D2Q9 wind tunnel and the weather simulation**
as the four standard stress tests. Plan reuse, physical storage reuse and CUDA executable reuse now have
separate counters. The [direct controls](../../benchmarks/stress/replay/README.md)
and [persistent bindings](../../benchmarks/stress/bindings/README.md)
favored replay for prepared Granite steps and both field simulations before
[direct allocation reuse](../../benchmarks/stress/allocations/README.md).
The latest [Qwen4 Wide comparison](../../benchmarks/stress/qwen-replay/README.md)
slightly favors replay. Keep replay opt-in until gains hold across workloads.

| Priority | Status | Deliverable | Acceptance check |
| --- | --- | --- | --- |
| S | [Implemented in #210](validation.md#resident-slice-outputs) | Export contiguous resident Slice views | Check nested views, sibling lifetimes, unaligned bytes and a matrix consumer. Measure transfers, wall time and live bytes on Metal and CUDA. |
| S | [Implemented in #211](validation.md#resident-slice-updates) | Update a resident slice | Reuse exclusive storage, preserve aliases on shared writes and verify cancellation and retry without a host round trip. |
| S | [Implemented in #212](validation.md#dependent-cuda-graphs) | Queue dependent CUDA graphs | Defer waits to explicit boundaries. Check cross-graph hazards, delayed errors and cancellation against synchronous execution. |
| S | [Implemented in #213](validation.md#shared-resident-memory) | Account for shared allocations across graphs | Charge each backing allocation once across views, cached weights and in-flight submissions. Verify release at the last use under a tight budget. |
| S | [Implemented in #214](validation.md#plans-for-varying-shapes) | Reuse plans across varying shapes | Alternate shapes and budgets. Check cache hits, invalidation, planning time and output order against fresh plans. |
| S | [Baseline recorded](../../benchmarks/stress/README.md) | Establish comparable traces for all four workloads | Save the [baseline and correctness checks](#validation-protocol) for the current revision. Distinguish selected optimizations from executed work. |
| S | [Implemented in #227](../../benchmarks/stress/qwen-cuda/README.md) | Reuse physical buffers in resident graph sequences | Start with Qwen4 decode and weather stages. After warm-up, reuse scratch for stable shapes. Account for retained outputs, views and in-flight users under #213. Test cancellation, retry and budget cuts. |
| S | [Implemented for CUDA](../../benchmarks/stress/replay/README.md) | Replay stable regions around dynamic work | Detect compatible runs in DeviceSession and ResidentPipeline. Check changed bindings, indices, shapes, memory pressure and deferred errors. Report executable counters independently of plan hits. |
| A | [Implemented for CUDA](../../benchmarks/stress/bindings/README.md) | Plan persistent bindings across repeated regions | Prefer prior physical slots, retain kernel arguments, rebind changes and preserve live snapshots under pressure. |
| A | [Implemented for Metal](../../benchmarks/stress/metal-bindings/README.md) | Reuse Metal dispatch plans, arguments and physical slots | Rebind dynamic inputs and views. Keep idle scratch across stages within budget. Check tail batches, retained outputs and pressure fallback. |
| A | [Implemented for Float32 ReduceSum on CUDA and Metal](../../benchmarks/stress/reduction/README.md) | Fuse elementwise operations across compatible reductions | Cover normalization, gated sums and field diagnostics. Preserve axes, accumulator type, shared outputs and exceptional values. Compare launches and intermediate bytes with fusion disabled. |
| A | [Implemented on CUDA and Metal](../../benchmarks/performance/repeated-region/README.md) | Carry state through repeated graph regions | Define ordered scan semantics for state, per-step inputs and sampled outputs. Compare sequential updates with a fused rank-one update and a grid loop. Preserve observation order, alias safety and early exits. |
| A | [Implemented in #216](../../benchmarks/performance/auto-batch/README.md) | Batch independent Float32 vector projections | Compare dependency levels, result order, packing, launches and peak live bytes on Metal and CUDA. |
| A | [Implemented](../../benchmarks/stress/qwen-cuda/README.md#resident-batching-and-fusion) | Plan eligible Qwen4 prefix batches from live stage estimates and enable resident CUDA expressions | Check 32-row boundaries and forced splits. |
| A | [Implemented on CUDA and Metal](../../benchmarks/performance/lifetime-batches/README.md) | Derive batch stages from graph lifetimes and reuse programs across alternating shapes | Expose independent work in resident submissions to #216 and #217 where legal. Price packing and extra live buffers, reuse matrix results across adjacent projections and test smaller chunks under pressure. |
| A | [Implemented in #217](../../benchmarks/performance/loop-batch/README.md) | Lift independent work out of bounded Float32 loops | Separate loop-carried state from projections that can run across iterations. Preserve early termination and sampled outputs. |
| A | [Implemented on CUDA and Metal](../../benchmarks/performance/grouped-rows/README.md) | Group rows by device-resident indices | Reuse the generic Float32 path from #218. Group rows and restore order without host readback, including empty groups and repeated indices. Model changes remain on hold. |
| A | [Implemented for Float32 maps on CUDA and Metal](../../benchmarks/performance/strided-consumers/README.md) | Extend views to strided consumers | Compose arbitrary permutations and fixed-start inner slices on either input. Keep dense outputs for incompatible readers. Compare intermediate device writes. The [MatMul path](../../benchmarks/performance/transpose-fusion/README.md) still covers final-axis swaps. |
| A | [Implemented on CPU, CUDA and Metal](../../benchmarks/performance/half-storage/README.md) | Float16 and BFloat16 storage | Float32 elements with two-byte storage, direct products and explicit expansion. Test ties, exceptional values, mixed inputs, transfers, time and peak bytes. CUDA standalone DeviceMatrix still requires plain floating inputs or its existing quantized formats. |
| A | [Implemented for Float32 Conv2d](../../benchmarks/performance/convolution/README.md) | Convolution | Direct CPU, CUDA and Metal kernels with asymmetric padding, strides, dilation and groups. Eight shapes verified without a patch matrix. |
| A | [Implemented for Float32](../../benchmarks/performance/scatter/README.md) | Scatter and scatter-add | CPU, Metal and CUDA apply updates in index order. Tested collisions, out-of-bounds indices and repeatability across axes. GPU scans each index vector per output element. |
| A | [Implemented in the IR](../../benchmarks/performance/redundant-ops/README.md) | Eliminate redundant graph operations | Explicit shape-specialized common subexpression elimination and layout simplification. Checked shared values, multiple outputs, numerical exceptions, kernel counts and peaks on CPU, Metal and CUDA. |
| A | [Implemented in the runtime](../../benchmarks/performance/weight-blocks/README.md) | Fetch selected weight blocks from storage | Compact host-selected axis-zero slices, coalesce adjacent reads and retain complete ranges in a bounded host cache. Measured physical reads, transfers, retry cost and peaks on Metal and CUDA. |
| B | On hold | Validate ROCm on AMD hardware | Resume when a physical AMD GPU is available. Keep simulator and hardware evidence separate. |
| B | On hold | Physical CUDA peer transfers | Resume when two physical CUDA GPUs are available on one host. |

### v0.6.0 release review (#244)

The eight S and fifteen A entries have implementation or baseline evidence
within their stated scope. Both B hardware checks remain on hold. Keep the
feature set fixed through release. See the [four-workload results](../../benchmarks/stress/v0.6.0/README.md)
and [validation record](validation.md#v060-release-candidate).

| Area | Status | Evidence and next action |
| --- | --- | --- |
| Common benchmark | Verified | The runner separates short and long trials. Release reports require all four backends, check sampling intervals and preserve numerical failures. |
| Numerical accuracy | Known exceptions | All 312 short comparisons pass. The 48 long weather failures and two Granite CUDA token differences match the reference. Keep the original tolerances and disclose the exceptions. |
| Performance | Monitor | Qwen4 Wide 128 CUDA prefill did not reproduce the reported sustained 3–4% drop. Paired decode throughput fell 0.73–0.96% vs #240. Keep these data as the next comparison point. |
| Compatibility | Verified before version bump | ABI 3 callers with old and current headers, new storage codes, package verification, handbook and feature matrix passed. Repeat package verification on the versioned tree before publishing. |

### Standard stress tests

Use the same application inputs on either side of a runtime change. Each
case exposes a different way of expressing repeated work. Keep a direct
or unoptimized control even when a specialized path is faster.

| Workload and fixed inputs | Current execution path | Correctness and performance signals |
| --- | --- | --- |
| [Granite 3.1 1B A400M](../../benchmarks/granite/README.md), Q8_0, prompts 128 and 4096, 128 fixed decode steps | [PreparedQ8](../../tensor-engine-llm/src/prepared.rs) binds input, output and shared scratch for serial CUDA execution. Compare prepared direct and replay with the existing path. | Check top-1 IDs and KV growth. Separate setup, prefill and decode rates, scratch bytes and graph replays. |
| [Qwen4 Wide](../../tensor-engine-llm/examples/qwen4/README.md), synthetic two-layer model, prompts 32 and 128, 16 fixed decode steps | [Resident execution](../../tensor-engine-llm/src/qwen4/resident/mod.rs) caches plans. [Prefill](../../tensor-engine-llm/src/qwen4/resident/prefill.rs) batches through the final token before terminal attention and uses a [compact scan](../../benchmarks/stress/qwen-cuda/README.md#compact-scan-and-cached-bf16-products) on supported queues. Metal and CUDA keep batched prefill routing IDs on device. Streamed decode can still read selectors. | Check prediction IDs, recurrent state and routed row order. Separate projections, recurrence and expert work. Count allocations, events and host reads per token. |
| [Wind tunnel](../../examples/lbm/lbm.py), D2Q9 cylinder, 256 × 96, Re 100 | A TE loop gathers neighbors, updates nine populations and samples through collect. Run 256 steps sampling every 8, then 4096 every 64. | Compare every sampled population, boundaries and sample order against the original loop. Record time per step, lattice updates/s and history bytes separately from scratch. |
| [Weather](../../examples/weather/run.py), 16³ warm bubble, 0.5 s steps, 1200 and 2400 steps | A host loop invokes three Runge–Kutta graphs and Kessler physics. The GPU runner defaults to resident fields on macOS. Check actual transfers on CUDA. | Compare fields every 600 steps, water inventory and Courant decisions. Record time per stage and step, readbacks and waits. Use the [Float64 diagnostic](../../examples/weather/diagnose.py) to investigate the first divergence. |

### Shared patterns and missing optimizations

| Pattern | Evidence across applications | Generalization still needed |
| --- | --- | --- |
| Stable work with changing data | Granite reuses bound scratch. Qwen4 changes token IDs and routes. Wind changes populations. Weather alternates stage inputs. | Reuse binding plans across compatible submissions. Preserve live snapshots and account for driver memory separately from scratch. |
| State passed from step to step | KV appends, DeltaNet rank-one updates, lattice streaming and RK stages depend on previous results. | Represent state and observation boundaries explicitly. A scan must respect sequential dependence. Grid updates must read the old grid until all neighboring reads finish. |
| Independent work around state | Prompt projections and independent grid sites can run together. Qwen4 constructs a Rust loop while wind uses a TE loop. | Resident submissions can batch independent projections in one graph or a fixed loop. BatchStats reports selection, packing and peak storage. A Rust loop across separate submissions still hides cross-step work. |
| Reduction and pointwise chains | Attention normalization, Qwen4 channel mixing, D2Q9 moments and weather diagnostics combine many small operations. | Reuse the existing fusion machinery across compatible producer and consumer operations. Test shared intermediates and reductions whose result controls host execution. |
| Indexed reads and layout | Expert selection and KV lookup vary with data. Wind links and weather neighbor tables usually stay fixed. | Distinguish dynamic grouping from reusable index maps. Keep indices resident, propagate strides and avoid materializing full permutations when a consumer can read the layout. |
| Observation and synchronization | Token predictions, sampled populations and stability checks expose selected values to the caller. | Wait only for required outputs. Discard speculative stage results after a failed check and prevent stale output publication on retry. |

### Component measurements

[Metal component tests](../../benchmarks/stress/metal/README.md) now isolate
queue completion, readback registration, vector projections, alternating
buffer sizes, fused RMS normalization, neighbor reads and ordered rank-one
updates. Use short stage probes for the three RK stages, physics and a
single wind step. Metal, CUDA and HIP reuse idle buffers
under a finite budget without guaranteeing stable addresses. The
[resident pool probe](../../benchmarks/performance/resident-pool/README.md)
tracks warm allocations and peak capacity across changing shapes. The four-workload reports distinguish preferred slots from ordinary pool reuse. [Metal](../../benchmarks/stress/metal/automatic-scan/README.md)
and [CUDA and ROCm](../../benchmarks/stress/automatic-scan/README.md)
recognize unrolled rank-one scans in resident graphs with a final state
and ordered projections. The [explicit scan API](../../benchmarks/performance/explicit-scan/README.md)
also runs on all three backends with the same resident input layout.
[Single-row stencil fusion](../../benchmarks/performance/stencil-fusion/README.md)
and [wide RMS normalization](../../benchmarks/performance/rms-fusion/README.md)
use shared matchers across Metal, CUDA and HIP. The [repeated region tests](../../benchmarks/performance/repeated-region/README.md)
cover sampled observations, early exits and grid loops. Multi-row stencil
fusion is covered in v0.7.0. AMD hardware validation is on hold.

### Follow-up on persistent bindings

The [CUDA allocation audit](../../benchmarks/stress/allocations/README.md)
found repeated allocations in the default C graph path. Direct submission
now recycles buffers on TE-owned streams independently of capture. Wind
uses 24 driver allocation calls and weather uses 75 at both tested lengths.
Granite and Qwen4 already stop allocating after initialization and warm-up.

CUDA retains argument storage across successful replays. Wind kept roughly
55% of node parameters unchanged. Weather updated every node. An executable
hit alone does not establish that the addresses stayed stable.

[Metal dispatch reuse](../../benchmarks/stress/metal-bindings/README.md)
is opt-in. Weather used 86 physical graph allocations at both lengths,
with no increase in peak capacity. It reused pool storage across
different operations. Wind also reused the same physical slots.
Qwen4 reused dispatch plans but showed no consistent timing gain.
Keep plan hits, physical slot matches and allocation counts separate.

### Validation protocol

1. Use the [Granite controls](../../benchmarks/granite/README.md),
   [Qwen4 inputs](../../benchmarks/qwen4/README.md) and
   [simulation fixtures](../../benchmarks/performance/cross-platform/simulations.py).
   Record revision, input hashes, precision, backend, hardware, driver,
   affinity, budget and sampling policy. Pin black benchmarks with
   [on-black](../../benchmarks/performance/on-black). Keep saved results when
   conditions match. Treat llama.cpp as a separate external reference.
2. Run the short cases on both host CPUs, M4 Pro Metal and black CUDA
   where supported. Record unsupported paths and actual fallback. Use
   long cases for release validation. Compare each backend with its own
   baseline and a CPU reference. Record exact mismatches, absolute and
   relative errors, non-finite values and the first differing step.
3. Separate initialization, first execution and warm median with spread.
   Collect timings without tracing. In diagnostic runs record plan hits,
   buffer allocations, graph captures, launches, waits, transfer counts
   and bytes by direction, and peak live host and device bytes. Distinguish
   logical Metal copies from physical bus traffic and graph operations
   from hardware dispatches.
4. For a shared runtime optimization, demonstrate the mechanism in two
   applicable workloads, including a simulation whenever applicable.
   Report all four outcomes, including unchanged or ineligible cases.
   Check full and constrained budgets. Explain regressions before closing
   the item. Keep model-specific kernels in tensor-engine-llm and test
   shared optimizations without model-name checks or application rewrites.

## v0.5.0 priorities

ARM64 CPU correctness is the first release priority. Check arithmetic and
actual kernel execution on Linux ARM64 and Apple silicon, including systems
without DotProd. Keep GPU placement visible and validate optional backends
separately. Use [v0.4.0](validation.md) as the cross-platform baseline.

| Priority | Status | Deliverable | Acceptance check |
| --- | --- | --- | --- |
| S | [Implemented in #199](validation.md#arm64-matrix-kernels) | Verify ARM64 matrix kernel dispatch | Compare Float32, Float64, Int8 and Q8_0 with exact references. Exercise NEON, NeonDot and Portable separately, including a CPU without DotProd. |
| S | [Implemented in #200](validation.md#cpu-operator-comparison) | Compare ARM64 and x86-64 operator results | Replay the same inputs on both architectures. Check output types, shapes, integer saturation, non-finite values and numerical error bounds. |
| S | [Implemented in #201](validation.md#graph-transformations) | Check graph transformations against CPU references | Vary row counts, tile boundaries, packing, fusion and placement. Verify output order, numerical errors and actual device execution. |
| S | [Implemented in #179](validation.md#c-simulation-results) | Select Metal through the C interface | Preserve existing CUDA callers. Run the wind tunnel loop with sampled collection from Python on both GPUs. Compare intermediate states and final outputs with CPU. |
| S | [Implemented in #183](validation.md#backend-preflight) | Report backend limits before execution | Identify Float64 arithmetic and conversions on Metal, show the CPU steps and transfers, and allow callers to reject fallback. Preserve Float64 bits in structural operations. |
| A | [Implemented in #184](validation.md#large-top-k) | Large top-k on CUDA and Metal | Keep Float32 values and indices on the GPU for k = 65 and length 2,049. Compare ties and boundary sizes with CPU. Check Float64 on CUDA. |
| A | [Implemented in #180](validation.md#metal-fusion-on-the-m4-pro) | Metal expression fusion and matrix epilogues | Compare fused and separate operations across logical rows. Check placement, dispatch count and temporary bytes for bias and activation. |
| A | [Implemented in #186](validation.md#software-float64-on-metal) | Software Float64 on Metal | Check add, subtract, multiply, reductions and matrix products against CPU, including transfer bytes and latency. |
| A | [Implemented in #187](validation.md#automatic-float64-placement) | Account for software Float64 and host transfers on Metal | Compare measured CPU, GPU and mixed placements on M4 Pro against #186 and rectangular products. |
| A | [Implemented in #185](validation.md#metal-column-codecs) | Metal ALP and T64 operations | Compare decoding and direct reductions with CPU on partial blocks and exceptional values. Report any precision restrictions. |
| A | [Implemented in #181](validation.md#metal-plan-reuse) | Reuse Metal execution plans and keep intermediate tensors resident | Replay new inputs, rebuild on shape, budget or output mode changes and compare outputs, copies and live bytes with #180. |
| A | [Implemented in #182](validation.md#metal-transfer-overlap) | Overlap Metal transfers and computation | Check input lookahead at different budgets, readback fences and lifetimes, then measure overlap and peak bytes for the wind tunnel. |
| B | [Implemented in #188](validation.md#resident-granite-on-metal) | Resident packed Granite inference on Metal | Exercise Q8_0 prefill and decode, paged KV reuse, continuous batching and cancellation. Compare with CPU and record actual placement. |
| A | [Implemented in #204](../../benchmarks/performance/README.md#resident-graph-chains-on-metal) | Queue dependent resident graphs and reuse structural plans | Check delayed errors, plan invalidation, wait time and fixed-continuation predictions on Metal. |
| A | [Implemented in #205](validation.md#metal-transpose) | Tile standalone tensor permutations | Verify bit preservation across widths and tile boundaries. |
| A | [Implemented in #206](validation.md#partial-tiles-in-batched-left-transposes) | Fuse Float32 transposes into matrix products | Check partial tiles, live memory, outputs and dispatch counts. |

### Validation work

| Status | Coverage still needed | Acceptance check |
| --- | --- | --- |
| Recurring | Repeat the four-backend checks for each release candidate | Archive the revision, placement, timings and pairwise errors. [#202 results](validation.md#v050-release-validation) cover 4,096 wind tunnel steps. |
| On hold | Physical CUDA peer transfers | Verify expert routing on two GPUs in one host when hardware is available. |

## v0.4.0 milestones

Use the same graph and inputs across budgets. A split must preserve
operator boundaries, including the point at which an integer result
saturates. Keep the physical CUDA peer experiment on hold.

| Priority | Status | Deliverable | Acceptance check |
| --- | --- | --- | --- |
| S | [Implemented in #169](../../benchmarks/performance/README.md#precision-across-sum-tiles) | Carry wide partials across `reduce_sum` tiles | Check cancellation and saturation across budgets, offsets and uneven tails on CPU, CUDA and Metal |
| S | [Implemented in #170](../../benchmarks/performance/README.md#integer-products-across-k-panels) | Split same-type integer matrix products along K | Compare all eight types against full products, including cancellation beyond 128 bits, final saturation and operands larger than VRAM |
| S | [Implemented in #171](../../benchmarks/performance/README.md#graph-tiles-on-arbitrary-axes) | Plan graph tiles on arbitrary axes | Propagate ranges through transposes, broadcasts, branches and reductions. Check outputs, traffic and both memory budgets |
| S | [Implemented in #172](../../benchmarks/performance/README.md#shared-weights-from-storage) | Stream shared weights larger than host RAM from storage | Read only requested panels, bound staging space, and check cancellation and retry against a reproducible source |
| A | [Implemented in #173](../../benchmarks/performance/README.md#resident-weights-in-joint-search) | Include resident keyed weights in joint placement and fusion | Compare cold, warm and evicted states against exhaustive planning on small graphs |
| A | [Implemented in #174](../../benchmarks/performance/README.md#direct-column-reductions) | Consume ALP and T64 blocks directly in operators | Compare against explicit decoding for correctness, temporary bytes and time on partial blocks |
| A | [Implemented in #175](../backends.md#verified-graph-placement) | Close CPU, CUDA and Metal operator coverage gaps | Test the type and operator matrix with placement assertions and publish any required fallbacks |

#170 uses three 64-bit words for a dot product. This preserves cancellation
past the signed 128-bit range of the two-word sums in #169. GPU panels
are opt-in. In the [black comparison](../../benchmarks/performance/README.md#integer-products-across-k-panels)
they beat CPU fallback for the oversized weight and 9 of 32 smaller cases.

## Single-GPU runtime milestones

All four milestones below are implemented. The v0.5.0 work above extends
their coverage across backends.

1. **Choose placement and fusion together across graph regions.**
   #165 adds an opt-in [joint planner](../../tensor-engine-runtime/docs/memory-management.md#joint-placement-and-fusion)
   for serial host calls with unkeyed inputs. Its minimum estimated cost
   matched exhaustive search in [81 cases on black](../../benchmarks/performance/README.md#joint-placement-and-fusion).
   Median paired execution time fell 16.68%, with higher preparation cost.
   The comparison includes exported intermediates. A runtime test checks
   a CPU-only consumer. Keyed caches and concurrent scheduling remain
   outside the joint search.
2. **Stream inputs and outputs under a host memory budget.**
   #166 adds [range-based input and output](../../tensor-engine-runtime/docs/memory-management.md#streaming-beyond-host-memory)
   for independent rows, single-axis tiles and repeatable summary passes.
   On black, [33 GiB inputs](../../benchmarks/performance/README.md#streaming-beyond-host-memory)
   exceeded physical RAM. Both independent rows and a reduction with a
   downstream consumer completed with a 96 MiB host tensor budget.
   Runtime tests cover ordered output, cancellation, retry and softmax.
3. **Preserve input types while widening intermediate arithmetic.**
   #167 implements [same-type arithmetic](../../tensor-engine-core/docs/tensor-semantics.md#arithmetic-precision)
   for all ten plain types. [Device checks](../../benchmarks/performance/README.md#widened-arithmetic)
   cover saturation, cancellation, floating overflow and Metal fallback.
4. **Avoid materializing converted inputs to matrix products.**
   #168 adds [CUDA UInt8 input fusion](../backends.md#uint8-inputs-on-cuda)
   with Float32 accumulation for dense products. The [25-shape comparison](../../benchmarks/performance/README.md#uint8-inputs-on-cuda)
   covers tails, timing, transfers and peak bytes. Tests also cover a
   second consumer and an exported conversion. Automatic fusion uses
   the small-row path. Larger products can opt in to save memory.

## Implementation sequence

Plan the dependencies together and land each algorithm with a separate
comparison against the preceding behavior. Keep the existing graph and
storage plan as the source of truth for aliases, consumers and exports.

1. **Partition work.** #122 splits dense products along rows and columns.
   [Calibrated tile selection](../../benchmarks/performance/README.md#cost-based-tile-selection)
   compares execution and transfer costs in both traversal directions.
   [Whole-graph streaming](../../benchmarks/performance/README.md#whole-graph-streaming)
   tiles logical rows and independent leading tensor axes. A single
   intermediate larger than physical VRAM ran on an RTX 4070 Ti SUPER.
   [Cross-tile reductions and softmax](../../benchmarks/performance/README.md#cross-tile-reductions-and-softmax)
   merge terminal results. [Interior reductions and softmax](../../benchmarks/performance/README.md#interior-reductions-and-softmax)
   pass completed summaries to downstream operations and stream weighted
   rows for a vector softmax product.
   [K tiling](../../benchmarks/performance/README.md#streaming-shared-weights-along-k)
   streams dense Float32 shared weights larger than physical VRAM and
   accumulates partial products on CUDA. [Quantized panels](../../benchmarks/performance/README.md#streaming-quantized-weights)
   preserve Q8_0 blocks and Int8 activation groups. Float64 panels use
   double precision throughout the reduction. The [branch scheduler](../../benchmarks/performance/README.md#overlapping-producer-and-consumer-tiles)
   can export row tiles for CPU readers while retaining shared weights.
2. **Schedule computation and transfers.** Use the same tile dependencies
   to estimate completion times on CPU workers, the device queue and copy
   engines. [CUDA tile pipelining](../../benchmarks/performance/README.md#overlapping-tiled-matmul-transfers)
   overlaps DMA with compute inside the existing budget.
   [Double-buffered K panels](../../benchmarks/performance/README.md#overlapping-k-panel-transfers)
   overlap weight uploads with CUDA accumulation.
   [Automatic K panel scheduling](../../benchmarks/performance/README.md#automatic-k-panel-scheduling)
   prices host staging, DMA contention and extra launches. It selected
   the faster recorded path in eight cases.
   [Pinned memory and concurrent K panels](../../benchmarks/performance/README.md#pinned-memory-and-concurrent-k-panels)
   account for slot capacity and per-session bandwidth under contention.
   Single-call decisions can defer an allocation to a later request.
   Future work should assess the cost over a sequence of requests.
   [Branch prefetch](../../benchmarks/performance/README.md#branch-prefetch)
   starts GPU-to-CPU transfers at the producer across graph branches.
   [Input prefetch](../../benchmarks/performance/README.md#host-input-prefetch)
   overlaps uploads with the preceding kernel under a device budget.
   The runtime
   [splits rows across CPU and GPU](../../benchmarks/performance/README.md#sharing-a-tiled-matmul)
   for calibrated shapes and
   [reuses a CPU worker and packed weights](../../benchmarks/performance/README.md#reusing-the-cpu-worker-and-packed-weights)
   within a session. The cost model accounts for
   [worker startup and panel cache misses](../../benchmarks/performance/README.md#planning-for-worker-startup-and-packing).
   [Concurrent sessions](../../benchmarks/performance/README.md#concurrent-tiled-matmul)
   sharing a model can select measured splits by active tiled calls.
   [Mixed-shape planning](../../benchmarks/performance/README.md#mixed-shape-contention)
   matches measured active workloads including budgets.
   [Shared device budgets](../../benchmarks/performance/README.md#shared-device-budgets)
   bound concurrent host-output calls with FIFO admission. Next, compare
   waiting with replanning smaller tiles when a request blocks the queue.
   Test staggered arrivals and alternating weights.
   Track tail latency as well as throughput.
3. **Share resources.** The [bounded GPU query queue](../../tensor-engine-runtime/docs/memory-management.md#scheduling-concurrent-queries)
   enforces admission and cancellation for host-output graph requests.
   [Shared weights](../../benchmarks/performance/README.md#shared-model-weights)
   now span model IDs on one device. #161 tracks per-device leases and
   budgets. Measuring peer traffic and scaling awaits a second CUDA GPU.
4. **Validate applications.** Exercise these paths in Granite. Keep paged KV
   allocation, continuous batching and specialized kernels in the LLM crate.
   Compare prefill and decode separately and test cancellation and release.

## Progress against the original review

Of the 19 items in the review, eighteen are implemented and one has partial coverage. Counts give every item
equal weight and do not estimate engineering effort. Numbers below refer
to actual GitHub pull requests. Future work has no assigned PR or date.

| Item | Priority | Status | Evidence or remaining scope |
| --- | :---: | --- | --- |
| General CUDA graph execution | S | Implemented | #77 [Float32 graph replay](../../benchmarks/performance/README.md#replaying-a-general-cuda-tensor-graph) |
| Common storage ownership and lifetimes | S | Implemented | #78 [Shared storage plan](../../benchmarks/performance/README.md#shared-storage-planning-for-cuda-replay) |
| Persistent buffer plan | S | Implemented | #79 [CUDA Graph bindings](../../benchmarks/performance/README.md#persistent-buffer-bindings-for-cuda-graphs) |
| CPU, GPU, transfer and synchronization costs | S | Implemented | #81 [Calibration](../../benchmarks/performance/README.md#operator-costs-for-device-placement) |
| Cost-based device placement | S | Implemented | #82, #85 [Opt-in placement for calibrated shapes](../../tensor-engine-runtime/docs/memory-management.md#cost-based-placement) |
| Automatic fusion across logical rows | A | Implemented | #94 [CUDA expressions and reductions](../../benchmarks/performance/README.md#multi-row-expression-fusion) |
| General MatMul epilogues | A | Implemented | #106 [Float32 bias with sigmoid, SiLU or square](../../benchmarks/performance/README.md#cuda-matmul-epilogues) |
| Asynchronous transfers and prefetch | S | Implemented | #75–77 overlap batches. Tiled MatMul overlaps transfers. Branch prefetch covers intermediate GPU-to-CPU edges. Host input prefetch uses completion events and planned eviction |
| Concurrent CPU and GPU scheduling | S | Implemented | #120 [Independent branches](../../benchmarks/performance/README.md#independent-cpu-and-gpu-branches) and #121 [eviction-aware scheduling](../../benchmarks/performance/README.md#branch-scheduling-under-memory-pressure). [Critical paths](../../benchmarks/performance/README.md#critical-path-branch-scheduling) use transfer dependencies at fixed placements |
| Products exceeding GPU capacity | S | Implemented | #122 [Runtime MatMul tiling](../../benchmarks/performance/README.md#tiled-products-under-a-device-budget). Verified oversized intermediates and [shared Float32 weights](../../benchmarks/performance/README.md#streaming-shared-weights-along-k). [Q8_0 and Int8](../../benchmarks/performance/README.md#streaming-quantized-weights) also stream. Float64 uses double accumulation |
| CPU and GPU sharing one MatMul | A | Implemented | [Calibrated row splits](../../tensor-engine-runtime/docs/memory-management.md#sharing-rows-with-the-cpu) for tiled Float32 products |
| Memory budget and resource management | S | Implemented | #85, #90–93 [Pressure simulation](../../benchmarks/performance/README.md#placement-under-gpu-memory-pressure) and [idle weight management](../../benchmarks/cuda-budget/README.md#weight-frequency) |
| End-to-end ClickHouse benchmarks | S | Implemented | #80, #89 [Concurrent queries](../../benchmarks/performance/README.md#concurrent-clickhouse-tensor-queries) and [inference](../../benchmarks/performance/clickhouse_llm/README.md) |
| Scheduling concurrent queries | S | Implemented | #145 [Bounded FIFO, memory admission and cancellation](../../benchmarks/performance/README.md#gpu-query-queue) |
| Sharing weights between models and requests | A | Implemented | #90–93 share capacity. #159 shares keyed immutable buffers across serialized requests on one device |
| General execution infrastructure in Granite | A | Implemented | #22, #57–58 use device sessions and common products. #160 [replays mixed CUDA graphs](../../benchmarks/granite/README.md#mixed-graph-replay) across sequences |
| Paged KV cache | A | Implemented | #146 [Granite CUDA Q8 page allocation, cancellation and reuse](../../benchmarks/granite/README.md#paged-kv-cache) |
| Continuous batching | A | Implemented | #147 [Packed prefill and decode with per-request KV pages](../../benchmarks/granite/README.md#continuous-batching) |
| Multi-GPU and expert parallelism | B | Partial | #148 [CUDA expert sharding](../../benchmarks/granite/README.md#expert-parallelism) ran on separate streams of one GPU. #149 [Metal and CUDA over SSH](../../benchmarks/granite/history/hybrid/README.md) split experts across two physical GPUs. #161 adds physical device budgets. CUDA peer transfers and scaling remain unverified |

## Independent work from partial items

The review table above tracks the original scope. Each row here names one
deliverable and the evidence needed to close it. Ten are complete and one is on hold.

| Original area | Priority | Deliverable and acceptance check | Status |
| --- | :---: | --- | --- |
| Oversized products | S | Plan panels by encoding and stream Q8_0 and Int8 shared matrices. Compare with CPU fallback above physical VRAM. | [Implemented and measured](../../benchmarks/performance/README.md#streaming-quantized-weights) |
| Oversized products | S | Stream Float64 panels with double accumulation. Check against CPU across memory budgets. | [Implemented and tested](../../tensor-engine-runtime/docs/memory-management.md#streaming-a-shared-matrix-along-k) |
| Transfers | S | Give the branch scheduler tile lifetimes. Test eviction during overlapping producer and consumer tiles. | [Implemented and measured](../../benchmarks/performance/README.md#overlapping-producer-and-consumer-tiles) |
| Transfers | S | Prefetch host inputs with completion events and budgeted eviction. Compare traffic and elapsed time with graph order. | [Implemented and measured](../../benchmarks/performance/README.md#host-input-prefetch) |
| Concurrent execution | S | Schedule independent branches by critical path including transfer dependencies. Compare makespan at identical placements. | [Implemented and measured](../../benchmarks/performance/README.md#critical-path-branch-scheduling) |
| Shared weights | A | Deduplicate immutable buffers across model IDs by content key and descriptor. Check cancellation, last-owner release and peak bytes. | [Implemented and measured](../../benchmarks/performance/README.md#shared-model-weights) |
| Granite | A | Replay a graph containing generic operators and model-specific kernels. Compare prefill and decode with direct execution. | [Implemented and measured](../../benchmarks/granite/README.md#mixed-graph-replay) |
| Multiple devices | B | Track per-device allocation ownership and budgets. Check release on cancellation and retry. | [Implemented and tested](../../tensor-engine-runtime/docs/memory-management.md#ownership-across-devices) |
| Multiple devices | B | Route experts across physical CUDA devices. Measure peer bytes and throughput against a single GPU. | On hold until two physical CUDA GPUs are available on one host |
| Multiple devices | B | Trace the differing greedy prediction in #149 to the first divergent operation. | [Traced and reproduced](../../benchmarks/granite/history/hybrid/README.md#first-divergence) |
| Multiple devices | B | Compare partitioned attention with a complete KV cache at equal precision, including uneven and fully masked partitions. | [Implemented and measured](../../benchmarks/granite/README.md#partitioned-attention) |

## Element types

Goal: a user does not need to know which operator accepts which type.
The [graph language](../../tensor-engine-ir/docs/graph-language.md#element-types)
lists the accepted types. A test compares that table with the implementation.

Three rules hold for every operator:

1. **Operators that move elements accept every type.** This includes
   `UInt8`. `Q8_0` is not a type but an encoding of `Float32`, so it is no exception.
2. **One operator `convert` goes between all types.** It
   takes the target type, and defines rounding, overflow and NaN once for
   all backends. `to_uint32` and `dequantize` of `Int8` are the same operator.
3. **Same-type arithmetic preserves the element type.** Addition,
   multiplication, summation and matrix products widen internally as needed.
   Use `convert` for float-only operators or to change the result type.

| Step | Status |
| --- | --- |
| Separate how elements are stored, `Encoding`, from what they are, `DType` | Implemented |
| Add the other integers of ClickHouse, from `Int16` to `UInt64` | Implemented |
| Add `UInt8` to `DType`, the C header, the graph language and the operators that move elements | Implemented |
| Add `convert` on the CPU, CUDA and Metal | Implemented |
| Widen arithmetic for `add`, `mul`, `reduce_sum` and same-type `matmul` | [Implemented and verified in #167](../../benchmarks/performance/README.md#widened-arithmetic) |
| Fuse `convert` into the operator that reads it, so that a `UInt8` input needs no `Float32` copy | Implemented for elementwise operators, `reduce_sum` and eligible dense `matmul` on CUDA |
| Add `Float64` kernels for graphs on CUDA | [Implemented and measured](../../benchmarks/performance/README.md#float64-graphs-on-cuda) |
| Decode or directly reduce ClickHouse `ALP` and `T64` blocks | Implemented on CPU, CUDA and Metal |
| Test every operator with every type from one table, and compare it with the documentation | Implemented |

The device must not change what a user can write, only where it runs.
[CUDA](../backends.md#any-operator-on-cuda) runs double-precision operations and
can replay homogeneous `Float64` graphs. [Metal](../backends.md#any-operator-on-metal)
uses software Float64 for addition, subtraction, multiplication, reductions
and matrix products. Conversions to and from other types still use CPU.

## Evidence and remaining work

1. **Fusion.** [Measured whole-graph selection](../../benchmarks/performance/README.md#cost-based-fusion)
   now compares CPU, separate CUDA kernels and fused CUDA kernels for
   calibrated single-output graphs. The largest gains came from avoiding
   transfers on small inputs. [Paired trials](../../benchmarks/performance/README.md#fusion-under-measurement-variability)
   check that switching GPU plans gives a consistent gain.
   [Interleaved CPU and GPU measurements](../../benchmarks/performance/README.md#placement-under-measurement-variability)
   check placement stability with warm and missing weights.
   [Per-region fusion](../../benchmarks/performance/README.md#fusion-in-branched-graphs)
   can change individual projections in fork and join graphs while
   retaining shared intermediates. [Automatic discovery and prepared
   plans](../../benchmarks/performance/README.md#automatic-fusion-discovery-and-plan-reuse)
   move selection and liveness analysis out of repeated calls.
   [Short CUDA transfers](../../benchmarks/performance/README.md#short-graph-transfers)
   reduced eight-row join latency. [Extending the bound to 16 KiB](../../benchmarks/performance/README.md#sixteen-kib-graph-transfers)
   reduced the 64-row join tail. [Pinned readback](../../benchmarks/performance/README.md#medium-cuda-graph-downloads)
   reduces the delay between medium output transfers.
   [Pageable reads and short Softmax lines](../../benchmarks/performance/README.md#wide-input-join)
   reduce latency variation on the 512×128 join.
   [Chunked downloads](../../benchmarks/performance/README.md#overlapping-large-graph-downloads)
   overlap DMA and CPU copies for 512 KiB through 1 MiB.
   [Comparison with #111](../../benchmarks/performance/README.md#comparison-with-111)
   covers the original placement suite and later fork/join graphs.
   Track one-row CPU overhead at matched weight offsets. Joint placement now prices
   resident shared inputs, spills and reloads across region boundaries for prepared host calls.
2. **CPU and GPU cooperation.** The opt-in [branch scheduler](../../tensor-engine-runtime/docs/memory-management.md#independent-branches)
   submits ready device work before independent CPU work and delays
   CPU reads of device results. Under pressure it compares live buffers,
   evictions and transfers across topological orders. Input uploads can
   start one step early. The opt-in critical-path scheduler prices CPU
   work, device work and transfer dependencies at fixed placements.
   Across 42 cases, the median change versus the existing scheduler
   was +0.15% in elapsed time. The existing scheduler remains the default
   when branch overlap is enabled.
3. **Oversized tensors.** #122 covers dense Float32 products with shared
   weights. At 2048 rows with a 2048×1024 matrix and 4 MiB budget,
   calibrated traversal cut uploads from 88 to 54 MiB. Pipelining overlapped
   61.11% of DMA time with computation for the same case.
4. **Multiple devices.** In #149 the M4 Pro and RTX 4070 Ti SUPER
   shared 21,760 expert routes. CUDA replay of the 10,982 Metal routes
   measured a relative L2 error of 1.14e-6. The split run matched 19 of
   20 greedy predictions. #162 reproduced the flip by changing a single
   layer-zero Down output by one ULP. #161 tracks device ownership and
   budgets. Peer traffic and scaling tests for #148 are on hold. #163 compared [partitioned attention](../../benchmarks/granite/README.md#partitioned-attention)
   with complete Float32 caches on one CUDA device. All 40 cases passed,
   including empty and uneven shards and fully masked rows.

Application-specific tuning and query scheduling are deferred while the
general runtime advances. Use the [four standard stress tests](#standard-stress-tests). Keep specialized
kernels in [tensor-engine-llm](../../tensor-engine-llm/README.md) and retain
the portable graph for correctness comparisons.

## Measurement criteria

Use [the release matrix](../../benchmarks/performance/README.md) and the
[budget sweep](../../benchmarks/cuda-budget/README.md) to compare CPU-only,
constrained and fully resident execution. Vary batch and tensor shape
independently. Check output order, shapes, rounding error and non-finite
values against CPU results. Record transfer counts and bytes, wait time,
logical peak memory and elapsed time separately.

The [residency](../../benchmarks/cuda-budget/README.md#weight-residency),
[competing models](../../benchmarks/cuda-budget/README.md#competing-models),
[partial eviction](../../benchmarks/cuda-budget/README.md#weight-eviction)
and [pricing](../../benchmarks/cuda-budget/README.md#weight-pricing)
experiments provide baselines for longer traces and host overhead studies.
