# Cross-platform validation

## Qwen4 shared projections

[Wide measurements and reproduction](../../benchmarks/stress/qwen-projections/README.md)
cover Metal on M4 Pro and CUDA on RTX 4070 Ti SUPER. Tests on the tiny
checkpoint compare combined prefill with uncombined sequential execution,
including continuation logits, resets and tight budgets. The resident batch
tests exercise both a one-byte budget change and a change that forces
a narrower group.

## Shared-input matrix products

The [projection tests](../../tensor-engine/tests/shared_input_products.rs)
passed on Apple M4 Pro CPU and Metal and on black CPU and RTX 4070 Ti SUPER
CUDA. Run `cargo test -p tensor-engine --features metal --test shared_input_products -- --include-ignored`
on macOS and substitute `cuda` on Linux. The GPU tests use strict resident
execution and compare every returned element with individual CPU products.
The small integer-valued Float32 inputs allow exact comparison.

- Three projections of widths 2, 5 and 3 at K = 128 with 256 input
  positions became one matrix product in both operand orders. Five outputs
  include a branch, a duplicate and a permutation. The CPU rewrite also
  covered two logical rows, a two-product chunk, gaps and overlaps.
- Separate matrices packed 5,120 payload bytes per submission. Adjacent
  slices reused the original matrix with zero packing. Both paths recorded
  zero host transfers during submission, before explicit result readback.
- A second submission with different resident weights reused the plan and
  returned the updated results. Zero workspace and an unprofitable small
  activation retained the original products.
- Product counts describe the selected graph. The [CUDA comparison](../../benchmarks/performance/shared-input-products/README.md)
  includes elapsed time and pre-change Nsight Systems launch counts.
  The calibrated CUDA planner retained seven of eight combinations. Metal
  and CUDA both rebuilt the cached plan when the dispatch estimate changed. The path requires `with_batch_stages()`.
  Existing model pipelines without this option keep their original plans.

## v0.7.0 release candidate

The [final validation](../../benchmarks/stress/v0.7.0/final/README.md)
records the release review after #281 and the CUDA query worker fix.
It uses the #263 numerical results as its baseline.

The [black rerun](../../benchmarks/stress/v0.7.0/idle/README.md) supersedes
the original black timings. It reused the Mac data. Run
`python3 benchmarks/stress/v0.7.0/idle/compare.py` for the three-way
comparison and matched controls.

The [#263 archive](../../benchmarks/stress/v0.7.0/README.md) covers develop
at `12233b0`. Run `python3 benchmarks/stress/v0.7.0/review.py` to compare
the two releases. Reproduce the original absolute checks with the
[shared runner](../../benchmarks/stress/README.md). Run both short and long
reports even when one fails.

The short check passed. Long weather still fails 48 comparisons. The
maximum errors, tolerances, conservation records and ordered predictions
match #244 on both hosts. The instrumented long replay reproduced each
backend's snapshots. Scheduled operations and fused counts stayed the
same across all 20 stage and backend pairs. Keep the timing controls
separate from the saved-run comparison because black had concurrent
CPU and memory load.

## Resident indices and storage

The [selection benchmark](../../benchmarks/performance/resident-weight-blocks/README.md)
covers an on-device TopK producer and a selected matrix product on Metal
and CUDA. Both paths preserve duplicate routes and output order. Check
selection time separately from complete calls. A smaller ID readback did
not consistently improve latency. The feature remains opt-in.

## v0.6.0 release candidate

The [#244 results](../../benchmarks/stress/v0.6.0/README.md) cover the
four stress tests on Mac CPU, Metal, black CPU and CUDA at 4d00e49.
The strict long test still fails. The [archive audit](../../benchmarks/stress/v0.6.0/review.py)
distinguishes unchanged errors from new deviations without relaxing that test.

Both hosts linked the C99 and C++17 clients from v0.5.0 and the current
tree against the new release static library with the corresponding GPU
feature enabled. All eight runs passed. The command sequence for the
old client starts with these files in a separate include directory.

```sh
git show v0.5.0:tensor-engine/include/tensor_engine.h > "$old/tensor_engine.h"
git show v0.5.0:tensor-engine/tests/c/test.c > "$old/test.c"
```

Compile with `cc -std=c99` or `c++ -std=c++17 -x c++`, use `-I"$old"`
and reset the language with `-x none` before linking the static library.
Use the same platform link flags as the simulation runner.
The c_abi, half_storage and shape_plans suites with ignored tests enabled
passed 15 cases on Metal and 14 on CUDA. These cover Float16 and BFloat16
storage codes, all storage bit patterns, device budgets and output reversal.
The separate default-feature Linux release workspace run passed 330 tests
and skipped 182. All nine workspace packages built and verified offline
at the existing version. No AMD hardware or multi-GPU peer test was run.

## Plans for varying shapes

[Hardware test](../../tensor-engine/tests/shape_plans.rs) · [Per-call samples](../../benchmarks/performance/resident-pipeline/shape-plans.csv)

Run `cargo test --release --locked -p tensor-engine --features metal --test shape_plans -- --include-ignored --nocapture --test-threads=1`
on Apple silicon. For black build with `--features cuda --no-run`
and launch the resulting test executable via `benchmarks/performance/on-black`
with the same test arguments. The CUDA samples use logical CPU 8.

Each pass alternates (rows, width) through (1, 127), (8, 127), (8, 257)
and (64, 512) for 32 cycles. The budget alternates between three and
eight times the input bytes on successive cycles, from 1,524 to
1,048,576 bytes. Capacities run in order 0, 1, 4, 4, 1, 0. Zero builds
a fresh plan and one reproduces last-shape retention for this graph.
Each pass ends by reversing the two outputs under the same graph ID.

The hit column includes the first four calls per pass. Times are medians
of the remaining 248 calls, excluding the output reversal. Plan time
covers lookup and binding or structural construction. Wall time includes
submission, validation, placement, uploads, execution and completion.
Graph parsing, CPU reference execution and output downloads are outside
the wall timer. Timing is opt-in and includes timer overhead.

| Device | Capacity | Hits / 256 | LRU evictions | Plan ns | Wall µs |
|---|---:|---:|---:|---:|---:|
| M4 Pro Metal | 0 | 0 | 0 | 292 | 119.90 |
| M4 Pro Metal | 1 | 0 | 254 | 333 | 124.19 |
| M4 Pro Metal | 4 | 248 | 0 | 125 | 125.17 |
| black CUDA | 0 | 0 | 0 | 515 | 16.33 |
| black CUDA | 1 | 0 | 254 | 542.5 | 16.57 |
| black CUDA | 4 | 248 | 0 | 176.5 | 15.38 |

At capacity four every recurring shape hit, including after budget
changes. Reordering the outputs invalidated all four entries in each
pass. Strict resident execution produced both GPU buffers in CPU order
and matched every Float32 sum and product exactly. Each call uploaded
one input, stayed within budget and performed no readbacks before
verification. Compared with fresh plans, wall time increased 4.4% on
Metal and decreased 5.8% on CUDA. The observed planning savings alone
do not explain those wall-time differences.

Runtime tests also cover constant flags, budget-sensitive sessions,
cross-ID LRU promotion, explicit invalidation and failed admission.
The Metal C adapter test alternates fused shapes, verifies two hits
and checks provider cleanup at model release.

## Shared resident memory

### Reusing a fresh upload for the result

[Wall samples](../../benchmarks/performance/resident-pipeline/shared-upload.csv) · [Metal waits](../../benchmarks/performance/resident-pipeline/shared-upload-trace.csv)

For the three Add graphs below, a 10 MiB budget covers a 4 MiB input
owner, two cached 2 MiB weights and one 2 MiB slot. In steady state
the first graph uploads its missing weight into that slot and writes
the result there in place. The other graphs reuse the slot in GPU
order after the caller drops each output. The first weight stays
uncached. All three results are checked during warmup and the last
queued result is checked after timing.

The two backends share the eligibility check. A single direct Float32
Add or Mul can consume a fresh keyed host upload at an idle queue
boundary when shapes match, there is one row, and allocating a separate
result would exceed the budget. The resident operand is read-only.
Tests repeat a key, reverse operands, read a sibling view and verify a
broadcast is rejected when a separate allocation would exceed budget.

Each timing column is the median in µs of 84 cycles. Manual and Previous
are saved runs from f5b0fe0 (manual) and 8fadf79 (shared). Control runs
the manual API alongside New. Deltas compare New to those three columns
in order. The last columns show new upload MiB, evictions and logical
peak MiB. Downloads were zero. Live and reservation peaks matched.

| GPU | Wait | MiB | Manual | Previous | Control | New | vs Manual | vs Previous | vs Control | H2D | Evict | Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| metal | End | 10 | 314.96 | 380.98 | 257.08 | 183.04 | -41.9% | -52.0% | -28.8% | 2 | 0 | 10 |
| cuda | End | 10 | 455.19 | 461.39 | 605.61 | 213.46 | -53.1% | -53.7% | -64.8% | 2 | 0 | 10 |
| metal | End | 11 | 302.25 | 413.10 | 254.25 | 185.90 | -38.5% | -55.0% | -26.9% | 2 | 0 | 10 |
| cuda | End | 11 | 454.32 | 462.43 | 604.64 | 211.07 | -53.5% | -54.4% | -65.1% | 2 | 0 | 10 |
| metal | End | 12 | 329.00 | 219.12 | 261.62 | 175.90 | -46.5% | -19.7% | -32.8% | 0 | 0 | 12 |
| cuda | End | 12 | 451.49 | 15.93 | 600.51 | 23.90 | -94.7% | +50.0% | -96.0% | 0 | 0 | 12 |
| metal | End | 13 | 349.75 | 231.60 | 266.00 | 182.40 | -47.8% | -21.2% | -31.4% | 0 | 0 | 12 |
| cuda | End | 13 | 453.80 | 15.88 | 612.68 | 24.00 | -94.7% | +51.1% | -96.1% | 0 | 0 | 12 |
| metal | End | 14 | 225.94 | 219.98 | 172.58 | 182.77 | -19.1% | -16.9% | +5.9% | 0 | 0 | 12 |
| cuda | End | 14 | 15.93 | 15.96 | 22.35 | 23.88 | +49.9% | +49.6% | +6.8% | 0 | 0 | 12 |
| metal | End | 16 | 219.69 | 222.13 | 177.02 | 173.96 | -20.8% | -21.7% | -1.7% | 0 | 0 | 12 |
| cuda | End | 16 | 15.90 | 15.96 | 23.08 | 24.54 | +54.3% | +53.7% | +6.3% | 0 | 0 | 12 |
| metal | Each | 10 | 893.31 | 795.94 | 544.75 | 637.04 | -28.7% | -20.0% | +16.9% | 2 | 0 | 10 |
| cuda | Each | 10 | 465.55 | 469.03 | 594.47 | 213.18 | -54.2% | -54.5% | -64.1% | 2 | 0 | 10 |
| metal | Each | 11 | 633.56 | 642.17 | 497.33 | 437.04 | -31.0% | -31.9% | -12.1% | 2 | 0 | 10 |
| cuda | Each | 11 | 467.55 | 468.20 | 602.33 | 212.60 | -54.5% | -54.6% | -64.7% | 2 | 0 | 10 |
| metal | Each | 12 | 624.23 | 461.71 | 471.42 | 408.67 | -34.5% | -11.5% | -13.3% | 0 | 0 | 12 |
| cuda | Each | 12 | 466.97 | 26.35 | 602.72 | 36.56 | -92.2% | +38.8% | -93.9% | 0 | 0 | 12 |
| metal | Each | 13 | 613.56 | 484.31 | 474.15 | 388.44 | -36.7% | -19.8% | -18.1% | 0 | 0 | 12 |
| cuda | Each | 13 | 466.73 | 26.27 | 641.12 | 35.86 | -92.3% | +36.5% | -94.4% | 0 | 0 | 12 |
| metal | Each | 14 | 472.48 | 447.04 | 387.08 | 392.13 | -17.0% | -12.3% | +1.3% | 0 | 0 | 12 |
| cuda | Each | 14 | 25.65 | 26.40 | 36.53 | 38.41 | +49.8% | +45.5% | +5.2% | 0 | 0 | 12 |
| metal | Each | 16 | 392.73 | 413.96 | 384.81 | 392.33 | -0.1% | -5.2% | +2.0% | 0 | 0 | 12 |
| cuda | Each | 16 | 25.58 | 26.56 | 33.38 | 36.74 | +43.6% | +38.3% | +10.1% | 0 | 0 | 12 |

On Metal, every traced steady-state cycle at 10 and 11 MiB waited once
(20 trials per budget, TE_METAL_TIMELINE=1). Median wait time fell from
225 to 139 µs and from 269 to 161 µs. Explicit waits after every graph
still occur in Each mode. Metal Each at 10 MiB was 16.9% slower than
its contemporary manual control.

On black the manual control also slowed substantially against the
saved runs. At 16 MiB queued CUDA rose from 15.90 to 23.08 µs for the
manual API. Shared execution rose from 15.96 to 24.54 µs. The upload
optimization is inactive once all weights fit. These runs do not
isolate the cause of the timing shift. The Metal wait count does not
describe CUDA host uploads.

### Queue pressure follow-up

[New samples](../../benchmarks/performance/resident-pipeline/shared-pressure.csv) · [Metal timeline summaries](../../benchmarks/performance/resident-pipeline/shared-metal-trace.csv)

Compare shared mode at f5b0fe0 (saved below) with the revised scheduler,
using the same graphs, run order and 84 samples per cell. End waits at
the end of three submissions and Each waits after every graph.
All transfer, eviction, live peak and reservation peak counters matched
the original shared run on both GPUs in every condition.

| Wait | Budget MiB | M4 Pro Metal µs | black CUDA µs |
|---|---:|---:|---:|
| End | 10 | 531.37 → 380.98 (-28.3%) | 462.83 → 461.39 (-0.3%) |
| End | 11 | 523.88 → 413.10 (-21.1%) | 463.06 → 462.43 (-0.1%) |
| End | 12 | 228.35 → 219.12 (-4.0%) | 15.82 → 15.93 (+0.7%) |
| End | 13 | 221.23 → 231.60 (+4.7%) | 15.86 → 15.88 (+0.1%) |
| End | 14 | 221.85 → 219.98 (-0.8%) | 15.87 → 15.96 (+0.6%) |
| End | 16 | 219.69 → 222.13 (+1.1%) | 15.80 → 15.96 (+1.0%) |
| Each | 10 | 883.06 → 795.94 (-9.9%) | 462.04 → 469.03 (+1.5%) |
| Each | 11 | 643.60 → 642.17 (-0.2%) | 468.28 → 468.20 (-0.0%) |
| Each | 12 | 505.00 → 461.71 (-8.6%) | 26.20 → 26.35 (+0.6%) |
| Each | 13 | 492.00 → 484.31 (-1.6%) | 26.24 → 26.27 (+0.1%) |
| Each | 14 | 466.17 → 447.04 (-4.1%) | 26.18 → 26.40 (+0.8%) |
| Each | 16 | 427.52 → 413.96 (-3.2%) | 26.33 → 26.56 (+0.9%) |

At 10 and 11 MiB the original scheduler drained the queue before it
tried to evict idle weights. An upload also prevented reuse of the
previous GPU output reservation. Those choices serialized all three
graphs. With TE_METAL_TIMELINE=1 the original 11 MiB run spent 377 µs
waiting across three command buffers. GPU work took 65 µs and uploads
115 µs. The manual run waited 161 µs on one command buffer with
63 µs of GPU work and 113 µs of uploads.

The revision reserves uploads separately, recycles output space in
queue order and evicts idle weights before waiting. Metal starts the
first graph during the second upload. If the third upload needs the
first weight’s space, it waits for the committed commands and leaves
the second graph open. A later reader of a shared root moves its last
use past that boundary. CUDA uses the full completion fallback if
eviction alone cannot release enough space.

In a separate trace the revised Metal run waited twice, totaling
225 µs at 10 MiB and 269 µs at 11 MiB (previously 351 and 377 µs).
Trace medians use trials 4–23 to exclude the first timeline flush
after warmup. GPU intervals can overlap waits and copies. Timings in
the table exclude tracing. Compared with the original manual path
(315 and 302 µs), the shared path still takes 21% and 37% longer.
Three different 2 MiB weights plus the 4 MiB owner and 2 MiB output
require 12 MiB to stay resident. Each tight-budget cycle still uploads
6 MiB and evicts three models. Logical peak stays at 10 MiB.

### Initial comparison at f5b0fe0

[Hardware test](../../tensor-engine/tests/resident_budget.rs) · [Raw samples](../../benchmarks/performance/resident-pipeline/shared-budget.csv)

Run `cargo test --release --locked -p tensor-engine --features metal --test resident_budget -- --ignored --exact measure_budget --nocapture`
on M4 Pro or substitute `cuda` on black. Runs a and d used the original order.
Runs b and c set `TE_UNIFIED_FIRST=1`. Each cell reports the median of
84 cycles across four runs after three warmup cycles per run.

Each cycle submits three Float32 Add graphs under different model IDs.
They alternate between overlapping 2 MiB views of one 4 MiB allocation
and rotate through three 2 MiB weights with LRU eviction. Drop each
2 MiB output before the next submission. The #212 API reserves the
4 MiB owner manually and includes the 2 MiB input in each 6 MiB working
set. The shared budget charges the owner once across graphs.
Times sum submission and completion waits, including pressure waits.
Each waits after every graph. End waits explicitly only after graph three.
Parsing, setup and exact result checks are outside timing.

Values run from manual to shared. Transfers, model evictions and memory
counts matched on both machines. D2H was zero outside verification.
Metal transfers count logical uploads. Live peak samples the owner,
distinct cached weights and current result after each submission.
The last column includes queued reservations and workspace in shared
mode. Neither measure includes driver or allocator pool overhead.

| Wait | Budget MiB | Metal µs | CUDA µs | H2D MiB | Evictions | Live peak MiB | Shared peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Each | 10 | 893.31 → 883.06 (-1.1%) | 465.55 → 462.04 (-0.8%) | 6 → 6 | 3 → 3 | 8 → 10 | 10 |
| Each | 11 | 633.56 → 643.60 (+1.6%) | 467.55 → 468.28 (+0.2%) | 6 → 6 | 3 → 3 | 8 → 10 | 10 |
| Each | 12 | 624.23 → 505.00 (-19.1%) | 466.97 → 26.20 (-94.4%) | 6 → 0 | 3 → 0 | 10 → 12 | 12 |
| Each | 13 | 613.56 → 492.00 (-19.8%) | 466.73 → 26.24 (-94.4%) | 6 → 0 | 3 → 0 | 10 → 12 | 12 |
| Each | 14 | 472.48 → 466.17 (-1.3%) | 25.65 → 26.18 (+2.1%) | 0 → 0 | 0 → 0 | 12 → 12 | 12 |
| Each | 16 | 392.73 → 427.52 (+8.9%) | 25.58 → 26.33 (+2.9%) | 0 → 0 | 0 → 0 | 12 → 12 | 12 |
| End | 10 | 314.96 → 531.37 (+68.7%) | 455.19 → 462.83 (+1.7%) | 6 → 6 | 3 → 3 | 8 → 10 | 10 |
| End | 11 | 302.25 → 523.88 (+73.3%) | 454.32 → 463.06 (+1.9%) | 6 → 6 | 3 → 3 | 8 → 10 | 10 |
| End | 12 | 329.00 → 228.35 (-30.6%) | 451.49 → 15.82 (-96.5%) | 6 → 0 | 3 → 0 | 10 → 12 | 12 |
| End | 13 | 349.75 → 221.23 (-36.7%) | 453.80 → 15.86 (-96.5%) | 6 → 0 | 3 → 0 | 10 → 12 | 12 |
| End | 14 | 225.94 → 221.85 (-1.8%) | 15.93 → 15.87 (-0.4%) | 0 → 0 | 0 → 0 | 12 → 12 | 12 |
| End | 16 | 219.69 → 219.69 (+0.0%) | 15.90 → 15.80 (-0.6%) | 0 → 0 | 0 → 0 | 12 → 12 | 12 |

The full working set fits at 12 MiB instead of 14 MiB. At 10–11 MiB
each weight still misses. The shared path drains queued readers before
reclaiming space for a host upload, costing up to 73.3% on queued Metal.
At 14–16 MiB both paths keep all weights and queued times differ by
less than 2%. These thresholds depend on the working set.

Both devices passed checks for a root held by two cache entries and
multiple views, copy-on-write at the budget boundary, compact byte
exports, and release after the final queued reader. A dropped 32-byte
owner stayed pending until completion. Releasing the last result then
left zero registered allocations.

## Dependent CUDA graphs

On black (RTX 4070 Ti SUPER), compare the #211 per-graph wait policy
with #212 using the same release binary. Each step doubles the preceding
Float32 result with `(add x x)`. Inputs are already resident. Both modes
use one stream, one cached plan and a 256 MiB budget. A test device
delegates to CUDA and times each call to `Device::finish`. The baseline
disables ordered submission to exercise the previous DeviceSession path.
The new path issues one finish for the whole chain. The kernels remain
ordered by their dependencies.

[Raw measurements](../../benchmarks/performance/resident-pipeline/cuda-chain.csv)
include two opposite execution orders and 21 timed samples per mode
and order after excluding three warmups. Run the [hardware benchmark](../../tensor-engine-cuda/tests/resident_chain.rs)
once with `TE_QUEUE_FIRST` unset and once with `TE_QUEUE_FIRST=1`.

```sh
cargo test --release --locked -p tensor-engine-cuda --test resident_chain \
  -- --ignored --exact measure_chains --nocapture
```

Medians below cover 42 chains per mode. Wall time includes plan lookup,
submission and completion, excluding parsing, initial upload and final
verification. Wait is the summed host time in finish calls, including
time waiting for kernels. It excludes any blocking inside other driver
calls. Peak is TE logical device memory, including the retained test
input, the preceding intermediate and the new result. It excludes driver
reserves. The two modes had identical peaks and zero H2D and D2H bytes
during execution. All final elements matched the CPU reference in both
orders at every shape and depth.

| Shape | Graphs | Wall µs before → after | Change | Wait µs before → after | Peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 | 1 | 5.91 → 5.81 | -1.7% | 3.59 → 3.49 | 32,768 |
| 64×64 | 2 | 11.78 → 7.41 | -37.1% | 6.45 → 2.18 | 49,152 |
| 64×64 | 4 | 24.39 → 13.16 | -46.0% | 13.82 → 2.77 | 49,152 |
| 64×64 | 8 | 49.25 → 23.79 | -51.7% | 28.61 → 2.76 | 49,152 |
| 64×64 | 16 | 98.75 → 44.68 | -54.8% | 57.19 → 2.80 | 49,152 |
| 64×64 | 32 | 198.64 → 88.13 | -55.6% | 113.09 → 2.87 | 49,152 |
| 257×129 | 1 | 5.98 → 5.83 | -2.5% | 3.67 → 3.53 | 265,224 |
| 257×129 | 2 | 11.89 → 7.53 | -36.7% | 6.63 → 2.34 | 397,836 |
| 257×129 | 4 | 24.74 → 13.38 | -45.9% | 14.10 → 2.90 | 397,836 |
| 257×129 | 8 | 50.22 → 23.85 | -52.5% | 29.19 → 2.90 | 397,836 |
| 257×129 | 16 | 101.15 → 45.30 | -55.2% | 59.57 → 3.04 | 397,836 |
| 257×129 | 32 | 202.43 → 87.46 | -56.8% | 118.50 → 3.05 | 397,836 |
| 1024×1024 | 1 | 11.45 → 11.13 | -2.7% | 9.22 → 8.87 | 8,388,608 |
| 1024×1024 | 2 | 22.95 → 18.35 | -20.0% | 17.23 → 13.06 | 12,582,912 |
| 1024×1024 | 4 | 46.55 → 32.28 | -30.7% | 35.12 → 21.99 | 12,582,912 |
| 1024×1024 | 8 | 93.33 → 62.90 | -32.6% | 72.92 → 40.15 | 12,582,912 |
| 1024×1024 | 16 | 184.11 → 122.45 | -33.5% | 142.28 → 77.36 | 12,582,912 |
| 1024×1024 | 32 | 371.36 → 240.03 | -35.4% | 288.17 → 155.00 | 12,582,912 |
| 4096×4096 | 1 | 221.34 → 221.24 | 0.0% | 218.99 → 218.85 | 134,217,728 |
| 4096×4096 | 2 | 1593.04 → 1347.25 | -15.4% | 1021.17 → 779.60 | 201,326,592 |
| 4096×4096 | 4 | 1997.79 → 1782.40 | -10.8% | 1437.93 → 1209.78 | 201,326,592 |
| 4096×4096 | 8 | 2886.64 → 2655.65 | -8.0% | 2315.83 → 2072.91 | 201,326,592 |
| 4096×4096 | 16 | 4663.20 → 4396.23 | -5.7% | 4070.28 → 3793.53 | 201,326,592 |
| 4096×4096 | 32 | 8213.30 → 7879.98 | -4.1% | 7578.41 → 7241.39 | 201,326,592 |

At depth 32, finish calls fell from 32 to one. For 257×129 most of
the accumulated wait disappeared. For 4096×4096 the remaining final
wait includes the large kernels and wall time fell only 4.1%. These
results describe a chain of additions. Other graphs may have internal
waits for uploads, staging reuse or host-visible checks.

Hardware tests also changed and immediately reused a host input across
19 submissions, crossed the staging capacity twice, dropped the queue,
and read back each result. A failing gather fed a second graph before
download reported the deferred error without touching the destination.
A clean retry succeeded. Cancellation between submissions and a separate
invalid submission both released cached weights. A runtime test checks
that cancellation before publication releases the result allocation.

## Resident Slice updates

Compare the existing Slice and Concat graph from #210 (develop
`dd44936`) with #211 on Apple M4 Pro and black (RTX 4070 Ti SUPER).
Both paths run in the same release binary with a 256 MiB pipeline budget.
The baseline joins the nonempty prefix, patch and suffix in order.
The new kernel writes only changed lanes in exclusive storage and
assembles a replacement in one pass when an overlapping view is live.

Each timing cell gives **exclusive baseline → update**, then
**shared baseline → update**, in µs. The peak column gives **baseline
(either ownership) / exclusive update / shared update**, in MiB.
These are TE logical device peaks including one input and one patch,
excluding allocator caches. Views retain the source once. All modes
recorded zero host staging and zero H2D and D2H bytes during the update.

| Logical rows × shape | Axis [start,end) | Metal (µs) | CUDA (µs) | Device peak (MiB) |
| --- | --- | ---: | ---: | ---: |
| 1 × 64×64 | 0 [0,1) | 151.42 → 142.73, 160.94 → 154.88 | 8.45 → 3.89, 8.25 → 5.21 | 0.0315 / 0.0159 / 0.0315 |
| 1 × 257×129 | 0 [17,80) | 170.90 → 140.15, 200.71 → 144.42 | 12.79 → 3.92, 12.55 → 5.29 | 0.3233 / 0.1575 / 0.2839 |
| 1 × 1024×1024 | 0 [512,768) | 243.37 → 154.98, 352.12 → 161.38 | 22.87 → 4.85, 22.58 → 8.88 | 12.0000 / 5.0000 / 9.0000 |
| 1 × 4096×4096 | 0 [0,1) | 953.08 → 139.42, 790.38 → 758.75 | 225.01 → 4.08, 774.93 → 767.04 | 128.0156 / 64.0156 / 128.0156 |
| 1 × 4096×4096 | 0 [2033,2065) | 1096.35 → 146.85, 1934.19 → 758.27 | 810.33 → 4.54, 801.93 → 763.77 | 160.7656 / 64.5000 / 128.5000 |
| 1 × 4096×4096 | 0 [2048,4096) | 916.31 → 466.21, 808.71 → 780.21 | 223.61 → 103.75, 760.48 → 752.56 | 160.0000 / 96.0000 / 160.0000 |
| 1 × 1024×1024 | 1 [5,36) | 282.02 → 135.69, 434.40 → 165.58 | 31.78 → 4.03, 31.64 → 9.51 | 12.1211 / 4.1211 / 8.1211 |
| 8 × 128×256 | 0 [1,65) | 205.94 → 139.42, 247.31 → 147.88 | 20.81 → 4.50, 20.68 → 6.37 | 3.5000 / 1.5000 / 2.5000 |

The 4096×4096 center update reduced live storage from 160.77 MiB to
64.50 MiB with exclusive ownership and 128.50 MiB while shared.
Holding a view changes the lifetime of the original allocation. Compare
against a baseline that holds the same view. For instance, the CUDA
first-row baseline took 225.01 µs exclusive and 774.93 µs shared. The
shared update still has to write 64 MiB, even for a 16 KiB patch.
Small timing differences in that case may be noise.

[Raw samples](../../benchmarks/performance/cross-platform/resident-updates.csv)
contain four rotations of the [benchmark](../../tensor-engine/tests/resident_views.rs).
Set `TE_UPDATE_ROTATION` to 0, 1, 2 and 3 in turn. Add `--features cuda`
before `--test` on Linux.

```sh
cargo test --release --locked -p tensor-engine --test resident_views \
  -- --ignored --exact measure_updates --nocapture
```

Each median pools 84 samples (four runs of 21 after three warmups).
Time includes submission and completion. Parsing, initial uploads, view
creation and verification downloads are outside the timer. Each run
reuses the same resident Float32 patch. The complete first and last
outputs matched CPU indexing exactly. Every retained view kept its
previous values. Separate hardware tests cover overlapping source and
destination ranges, writes to a view, an unaligned UInt8 patch, a chained
consumer, insufficient budget, cancellation before submission and retry.
A runtime test injects cancellation during completion to check publication.

## Resident Slice outputs

Compare develop `764bef3` with #210 on Apple M4 Pro and black (RTX 4070 Ti
SUPER). [Raw samples](../../benchmarks/performance/cross-platform/resident-slices.csv)
include both versions. Each row contains one process run and nanosecond
samples. Run the [same test](../../tensor-engine/tests/resident_views.rs)
in each checkout, copying the test file to the baseline. Add
`--features cuda` before `--test` on Linux.

```sh
cargo test --release --locked -p tensor-engine --test resident_views \
  -- --ignored --exact measure_slices --nocapture
```

Run before, after, after, before, before, after. Each shape uses a new
session with a 256 MiB budget, three warmups and 21 timed calls. Times
below are medians of 63 wall times per version in microseconds. Measure
`execute_batch_resident` with an already uploaded Float32 input. Exclude
the initial upload, consumer work and verification download. Each run
compared all elements of its final output with CPU indexing. All matched.
View creation only constructs metadata and retains the original buffer.

| Shape per row | Axis and half-open range | Metal before → after (µs) | CUDA before → after (µs) | D2H + H2D before (bytes) | Device peak before → after (bytes) |
| --- | --- | ---: | ---: | ---: | ---: |
| 64×64 | 0 [0,1) | 1.042 → 0.500 | 13.432 → 0.639 | 16,384 + 256 | 16,640 → 16,384 |
| 257×129 | 0 [17,80) | 7.833 → 0.458 | 29.820 → 0.641 | 132,612 + 32,508 | 165,120 → 132,612 |
| 1024×1024 | 0 [512,768) | 125.292 → 0.459 | 644.693 → 0.643 | 4,194,304 + 1,048,576 | 5,242,880 → 4,194,304 |
| 4096×4096 | 0 [0,1) | 1,644.417 → 0.458 | 22,132.585 → 0.633 | 67,108,864 + 16,384 | 67,125,248 → 67,108,864 |
| 4096×4096 | 0 [2033,2065) | 2,027.709 → 0.458 | 22,280.142 → 0.637 | 67,108,864 + 524,288 | 67,633,152 → 67,108,864 |
| 4096×4096 | 0 [2048,4096) | 2,290.125 → 0.417 | 24,843.119 → 0.641 | 67,108,864 + 33,554,432 | 100,663,296 → 67,108,864 |
| 1024×1024 | 1 [5,36) | 223.000 → 188.958 | 6.305 → 6.327 | 0 | 4,321,280 unchanged |
| 128×256, 8 logical rows | 0 [1,65) | 483.542 → 462.833 | 7.058 → 7.142 | 0 | 1,572,864 unchanged |
| 1024×1024 | 0 [0,1024) | 0.417 → 0.417 | 0.487 → 0.489 | 0 | 4,194,304 unchanged |

Both directions were zero after the change in every case. On Metal the
counters represent logical copies in unified memory. The last three
controls already avoided host staging. Inner columns and multiple rows
still use device kernels, and the full range reuses its owner directly.

TE peak counters include the source once and any extra live device
outputs. Host staging peaked at the owner size rounded up to eight bytes
before and zero after. These counters exclude test vectors, driver pools
and unrelated process allocations. A view retains its full backing store
until the last reference drops. Tests on both devices also verified this
lifetime, nested and sibling outputs, matrix multiplication at a nonzero
offset and GPU compaction of an unaligned three-byte UInt8 range.

## v0.5.0 release validation

The final run used develop `715ecc3`. Release workspace suites passed
311 tests on Apple M4 Pro and 259 on Linux x86-64, with 93 and 164
ignored respectively. The native ARM64 probe exercised NEON, NeonDot
and Portable. All 346 CPU comparisons matched exactly. Across 243
graph transformation cases, only fused GPU results differed between
hosts, with maximum absolute error 4.883e-4 and relative error 2.454e-7.

The [final wind trials](../../benchmarks/performance/cross-platform/v0.5.0/release-wind.csv)
used the same 4,096 steps and sampling interval as below. Each of the
four 54 MiB checkpoint files had SHA-256
`6fc500ca8e158a90833d9532604c2cf2616ce4cf8d6a3fd95f31d3a36c497d0c`.
The Metal Granite cancellation and page reuse test passed. The CUDA
ownership test needs the Q8_0 export in the workspace's `model/` directory.

After the version bump, 86 tests passed in the Metal-enabled C library
and Metal backend suites (11 ignored). The Linux CUDA run passed 168
tests with the ROCm-only Granite test filtered out. These suites overlap
the workspace tests. Both hosts passed the C99 and C++17 sanitizer
checks. Linux packaged and verified all eight publishable crates.
The host NVML version mismatch affected `nvidia-smi`. The CUDA driver
initialized and the tests ran on a physical RTX 4070 Ti SUPER.

### Earlier validation

On
[develop at 5df4a24](https://github.com/knoguchi/tensor-engine/commit/5df4a24a4bb408e1dd891d10d140ef97f24069c2)
all four backends agreed throughout the wind tunnel run.

### Time and working memory

Each time is the median of [three release runs](../../benchmarks/performance/cross-platform/v0.5.0/times.csv).
Each memory pair is the peak host / device bytes reported by TE, taking the
maximum for each space over all calls and trials. The numbers exclude Python
arrays, caller tensors outside the measured call, cached allocations and
driver overhead. Metal uses unified memory.

| Backend | Wind, ms | Wind host / device bytes |
| --- | ---: | ---: |
| Apple M4 Pro CPU | 3,100.04 | 114,130,944 / 0 |
| M4 Pro Metal | 932.08 | 113,246,208 / 4,521,984 |
| Intel Core i7-14700KF CPU | 4,129.38 | 114,130,944 / 0 |
| RTX 4070 Ti SUPER CUDA | 556.63 | 113,246,208 / 4,521,984 |

**Wind tunnel.** The 256 × 96 cylinder at Reynolds number 100 ran for
4,096 D2Q9 steps. TE collected all nine populations every 64 steps. The
timer covers the loop and collection after one warm-up, excluding the final
read into caller memory. The sampled history alone occupies 54 MiB.
All 384 comparisons (64 samples × six backend pairs) were exact. Metal
ran 3.33× and CUDA 7.42× as fast as their respective CPUs.

### Execution placement

A [separate instrumented build](../../benchmarks/performance/cross-platform/simulation_placement.py)
counted executed graph operations after fusion on each call, without enabling
synchronous runtime profiling. Every recorded output matched its uninstrumented
counterpart. Both GPUs executed the same [operation counts](../../benchmarks/performance/cross-platform/v0.5.0/placement.csv)
with zero CPU fallback. Python control, checks and transfers still use the
host. These counts describe materialized operations, which can issue multiple
hardware commands.

| Stage | Calls per run | CPU-only ops per call | GPU ops per call | Of which fused |
| --- | ---: | ---: | ---: | ---: |
| Wind loop body | 4,096 | 193 | 14 | 12 |

### Release test coverage

The serial release workspace suites passed 303 tests on macOS and 257 on
Linux, with 89 and 164 ignored respectively. Separate runs passed 42 tests
in the Metal-enabled tensor-engine crate and 168 tests across tensor-engine,
tensor-engine-cuda and tensor-engine-llm with CUDA enabled. The latter used
an exported Granite Q8_0 model and excluded the AMD-only Granite test. The
suites overlap. The independent 40-step Float64 wind reference passed on
all four paths.

## Graph transformations

The [Float32 fixtures](../../tensor-engine/tests/common/transforms.rs) use
1, 3, 4, 5 and 9 logical rows. Each row contains a 7×31, 8×32, 9×33 or
13×33 matrix. The last shape uses a shared permutation matrix. An independent
calculation checks the unpartitioned CPU result, including a Float64 sum.
The tests compare four output slots in order, including two different branches
of the same shape and one repeated output. Only the reduction allows a
difference, up to `1e-5 * (1 + abs(reference))`.

[CPU tests](../../tensor-engine/tests/transforms.rs) split batches at 1, 2 and
4 rows and reuse packed inputs. [Hardware tests](../../tensor-engine/tests/gpu_graph.rs)
verify the session profile for every call. Fusion replaces Add, Mul and
ReduceSum with one operation, reducing five GPU operations to three. For
5 and 9 rows, the tests also rebuild the fused plan for the short final batch.

A separate streaming test sets budgets for four logical rows or four or
five lines within each row. It records GPU submissions for every tile. At
each budget it first allows all operations on the GPU, then disables GPU
ReduceSum in the test adapter to force a CPU reduction. For example, 9 rows
of 13×33 at 6,088 bytes produce 36 tiles. The GPU executes 180 operations
in the first run and 144 in the second, with 36 reductions on CPU. These
are runtime operations, not hardware kernel launch counts.

### Results on Apple M4 Pro and Linux RTX 4070 Ti SUPER

Each host passed 243 comparisons against its own unpartitioned CPU.
Comparing 1,016,104 corresponding output elements between hosts gave the
same error bounds. There were no row or output permutations.

| Execution | Cases per host | Metal host max absolute error | Metal host max relative error | CUDA host max absolute error |
| --- | ---: | ---: | ---: | ---: |
| CPU row partitions and packed inputs | 75 | 0 | 0 | 0 |
| GPU without fusion | 20 | 0 | 0 | 0 |
| GPU with fusion | 28 | 4.883e-4 | 2.454e-7 | 0 |
| GPU streaming | 60 | 0 | 0 | 0 |
| GPU streaming with CPU reduction | 60 | 0 | 0 | 0 |

Run from the workspace root. Use a fresh output directory on each host.
The tests also run without `TE_TRANSFORM_DIR` when no snapshot is needed.

```sh
# Apple silicon
mkdir -p target/m4
TE_TRANSFORM_DIR="$PWD/target/m4" cargo test --locked --release -p tensor-engine \
  --test gpu_graph --test transforms -- --nocapture --test-threads=1

# Linux with CUDA
mkdir -p target/black
TE_TRANSFORM_DIR="$PWD/target/black" cargo test --locked --release -p tensor-engine \
  --features cuda --test gpu_graph --test transforms -- --include-ignored --nocapture --test-threads=1

# After copying both snapshots to one machine
python3 ci/compare_transforms.py target/m4 target/black
```

## CPU operator comparison

The [CPU test](../../tensor-engine-runtime/tests/cross_arch.rs) runs every
generic graph operator in isolation, including the internal wide partial sum
from the reduction planner. It shares fixtures with the accelerator tests.
Each report records two logical rows, the expression, input descriptors,
constant flags, input bytes, output descriptor and output bytes. The reports
use little-endian data. Compare builds of the same revision.

Linux CI publishes `cpu-report-aarch64` and `cpu-report-x86_64`. To compare
Apple silicon with both, download those artifacts into the workspace root
and run the following commands.

```sh
TE_CPU_REPORT="$PWD/mac.tsv" cargo test --release --locked -p tensor-engine-runtime --test cross_arch
python3 ci/cross_arch.py mac.tsv aarch64.tsv
python3 ci/cross_arch.py mac.tsv x86_64.tsv
python3 -B ci/test_cross_arch.py mac.tsv
```

The comparator requires identical inputs, shapes, types, encodings, integers,
Q8_0 blocks and zero signs. When +0 and -0 tie, CPU minimum returns -0
and maximum returns +0, including reductions and cumulative operations. NaNs must occur at the same positions. Infinity
signs must agree. For finite outputs, the absolute difference must be at most
`tolerance * (1 + max(abs(a), abs(b)))` with 1e-5 for Float32 and 1e-12 for
Float64. The report includes the maximum absolute and relative differences.
Python integers independently verify saturation after addition, multiplication,
matrix products and sums, and both halves of wide partial sums for all eight
integer types. The final command injects faults to test the comparator.

## ARM64 matrix kernels

For v0.5.0, run the CPU test on Apple silicon or Linux ARM64 from the
workspace root. The Linux profiles additionally require `qemu-user`.

```sh
bash ci/arm64-kernels.sh native
# Linux ARM64 only
bash ci/arm64-kernels.sh cortex-a53
bash ci/arm64-kernels.sh max
```

The [test](../../tensor-engine-cpu/src/arm64.rs) calls the public CPU
`matmul` entry point in three modes. The test-only mask can disable
features on the current thread. It cannot enable unsupported instructions.
Probes record the floating-point vector multiply-add, signed dot product
and portable multiplication paths. Production builds omit the probes
and masks. Portable identifies the Rust implementation, which the compiler
may itself vectorize.

| Test mode | Float32 and Float64 | Int8 and Q8_0 |
| --- | --- | --- |
| Native with DotProd | NEON | NeonDot with Portable for short column tails |
| Native without DotProd or DotProd masked | NEON | Portable |
| Portable only | Portable | Portable |

Use one and 43 logical rows with 17 output columns. This exercises direct
and packed byte products, including a final partial column group. The inner
dimension is 64 for Q8_0, 65 for floating point, and both for Int8. Each
activation block has magnitude 127 at its first element, making quantization
exact. The Q8_0 weights alternate scales 1 and −0.5. An independent integer
sum gives the exact answer for all 3,740 outputs per mode. Every case must
match both the expected execution paths and the reference values.

The Linux ARM64 job runs the native test and reuses the release binary under
QEMU. Cortex-A53 must report DotProd absent and the max profile must report
it present. Download the `arm64-kernel-results` artifact for the revision,
compiler, feature flags and per-case results. Local logs are in
`target/arm64/`. QEMU validates dispatch and arithmetic only.

## v0.4.0 cross-platform validation

The Mac and Linux CPUs returned identical values for all three graphs shown here.
Metal and CUDA passed the same numerical checks and ran every profiled
step of these graphs on the GPU. The wider operator suite also exercises
CPU fallback. See [actual placement](../backends.md#verified-graph-placement)
before choosing a backend.

These are pre-release results for source base `8b63db4` with the
validation harness in this change. They cover two physical machines.

| Host | CPU | GPU | System and tools |
| --- | --- | --- | --- |
| Mac | Apple M4 Pro | Apple M4 Pro, Metal | macOS 27.0.1 arm64, Rust 1.100.0 |
| black | Intel Core i7-14700KF | RTX 4070 Ti SUPER, 16 GB | Linux x86_64, Rust 1.92.0, CUDA 13.1, driver 595.112.07 |

## Same graphs on four backends

Times are median microseconds per call. Lower is faster. The last column
gives the largest absolute difference across all six backend pairs.

| Float32 workload | Mac CPU | Metal | Linux CPU | CUDA | GPU steps on each device | Max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 × 64 product, bias and ReLU | 11.54 | 434.88 | 7.19 | 39.99 | 4/4 | 1.79e-7 |
| 512 × 512 product, bias and ReLU | 3482.71 | 851.33 | 1676.22 | 307.46 | 4/4 | 1.91e-6 |
| D2Q9 cylinder, 448 × 240 | 1880.92 | 1392.29 | 5680.04 | 1545.61 | 193/193 | 0 |

On both hosts the CPU was faster for the small product. The GPU
was faster for the larger product and cylinder. These
measurements include moving inputs and outputs for one call. Reusing
resident data or running a whole trajectory can change that balance.

- Generate inputs once and copy the same bytes to both hosts. Compare
  all Float32 outputs of the final timed call. All 18 comparisons passed
  with finite values and `abs(a - b) <= 1e-4 + 1e-5 * abs(b)`.
- The [wind tunnel](../../examples/lbm/README.md) check covers one step
  and all 967,680 populations.
- Resolve the graph before timing. Use one logical row, one warm-up and
  11 measured calls to CPU `execute` or GPU `DeviceSession::execute`
  with a 256 MiB budget, no weight keys and no optional fusion. Count
  runtime steps in a separate profiled call. A step can launch several kernels.

Download the [Mac timings](../../benchmarks/performance/cross-platform/mac.csv),
[Linux timings](../../benchmarks/performance/cross-platform/black.csv) and
[pairwise errors](../../benchmarks/performance/cross-platform/accuracy.csv).

## Coverage and limits

| Release-mode suite | Passed | Failed | Ignored |
| --- | ---: | ---: | ---: |
| Mac workspace including Metal | 276 | 0 | 4 |
| Linux workspace with default features | 249 | 0 | 80 |
| Linux workspace with CUDA and ignored tests enabled | 368 | 0 | 0 |
| Linux CUDA inference examples, separate run | 3 | 0 | 0 |

Workspace counts overlap and include host tests. The Mac skips four
documentation examples. The default Linux run skips hardware tests.
The CUDA run requires [packed `granite-q8_0-v1` weights](../../tensor-engine-llm/README.md#resident-q8_0-weights) in `model/`
(`model.txt` and `weights.bin`). The older expanded format failed
the metadata check. The complete run passed after selecting the packed model.

- **Operator placement.** Each GPU reproduced the [238 saved cases](../../benchmarks/performance/history/operator-coverage/placement.csv).
  Metal recorded 184 GPU steps, 44 CPU steps and 10 views. CUDA recorded
  224 GPU steps, 4 CPU steps and 10 views. Metal falls back for Float64
  arithmetic and conversions changing to or from Float64. In v0.4.0 both backends
  fell back for large top-k. See [the new placement results](#large-top-k).
- **Streaming.** All [192 tiled sums](../../benchmarks/performance/cross-platform/tiles.csv)
  matched exactly across 32,771 elements, four budgets from 4 to 512 KiB,
  three positions and four types. The 12 Metal Float64 requests ran on
  the CPU. Peak bytes in the CSV describe runtime buffers.
- **Inference.** The small Granite test checks predictions, reset,
  weight reuse, a zero budget and recovery on both GPUs and a CPU
  fallback device. Only Linux CUDA ran the full packed model tests.
  One physical GPU cannot validate CUDA peer transfers.
- **Examples.** The Mac CPU also passed the wind tunnel step check
  through the C interface. The Metal results here use Rust.

## Reproduce

Use the same checkout on each host. Run the [fixture generator](../../benchmarks/performance/cross-platform/fixtures.py)
once with Python 3.12 and NumPy on the Mac. Replace `REMOTE` with the
Linux checkout path. Use a fresh output directory for each run.

```bash
python3 benchmarks/performance/cross-platform/fixtures.py
cargo run --release --locked -p tensor-engine --example cross_platform
cargo run --release --locked -p tensor-engine --example tile_sum
cargo test --release --locked --workspace --no-fail-fast
cargo test --release --locked -p tensor-engine-metal --test types operator_coverage -- --nocapture
REMOTE=/path/to/tensor-engine
ssh black "mkdir -p $REMOTE/target/fixtures"
scp target/fixtures/*.{te,txt,bin} "black:$REMOTE/target/fixtures/"
```

On Linux, run from the checkout root with the CUDA toolkit on PATH.

```bash
cargo run --release --locked -p tensor-engine --features cuda --example cross_platform
cargo run --release --locked -p tensor-engine --features cuda --example tile_sum -- --include-cpu
cargo test --release --locked --workspace --no-fail-fast
cargo test --release --locked --workspace --features tensor-engine/cuda,tensor-engine-llm/cuda --no-fail-fast -- --include-ignored --test-threads=1
cargo test --release --locked -p tensor-engine-cuda --test types operator_coverage -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-llm --features cuda --examples --no-fail-fast -- --include-ignored --test-threads=1
```

Back on the Mac, collect Linux outputs and [compare all pairs](../../benchmarks/performance/cross-platform/compare.py).

```bash
mkdir -p target/linux
scp "black:$REMOTE/target/fixtures/*.[01]" target/linux/
python3 benchmarks/performance/cross-platform/compare.py target/fixtures target/linux
```

## C simulation results

After v0.4.0, #179 added Metal to the C interface. The tables below use
the same two hosts as the Rust tests above. Both C99 and C++17 callers
built with the v0.4.0 header ran the new library on both GPUs.

| Host and backend | Wind tunnel, ms | Peak host / device bytes |
| --- | ---: | ---: |
| Mac CPU | 128.72 | 57,507,840 / 0 |
| Mac Metal | 149.64 | 56,623,104 / 4,227,076 |
| Linux CPU | 158.77 | 57,507,840 / 0 |
| Linux CUDA | 55.04 | 56,623,104 / 4,521,984 |

**Wind tunnel.** One `te_model_run` advances a 256 × 96 cylinder domain
at Reynolds number 100 for 256 D2Q9 steps. The loop collects every eighth
state. All four runs returned identical values for all nine populations
at all 32 checkpoints. CUDA took 35% of the Linux CPU time. Metal took
16% longer than the Mac CPU. Times are medians of ten calls after one
warm-up, including collection and excluding the final caller read.

Peaks are the largest [TE working memory](../../tensor-engine/docs/c-api.md#measure-memory)
values per space across calls. They exclude application arrays, cached
weights, unused pooled allocations and driver overhead. On Apple silicon
the two columns describe logical uses of unified memory. Collected wind
states alone account for about 27 MiB before copying into the final tensor.

See [individual trials](../../benchmarks/performance/cross-platform/simulation-times.csv)
and [pairwise comparisons](../../benchmarks/performance/cross-platform/simulation-errors.csv).

### Reproduce the C simulations

Use matching checkouts, Python with NumPy, a C compiler and the
[simulation driver](../../benchmarks/performance/cross-platform/simulations.py).
On the Mac set `REMOTE` to the checkout on black and run from the project root.

```sh
REMOTE=/path/to/tensor-engine
driver=benchmarks/performance/cross-platform/simulations.py
cargo build --release --locked -p tensor-engine --features metal
python3 "$driver" fixtures
python3 "$driver" measure
ssh black "cd $REMOTE && mkdir -p target/simulations && cargo build --release --locked -p tensor-engine --features cuda"
scp target/simulations/initial.bin target/simulations/initial.npz target/simulations/sampled.te "black:$REMOTE/target/simulations/"
ssh black "cd $REMOTE && python3 $driver measure"
scp "black:$REMOTE/target/simulations/black-*" target/simulations/
python3 "$driver" compare
```

The comparison writes `times.csv` and `errors.csv` under `target/simulations`.

## Metal transpose

On the M4 Pro, a strict device graph applied nine successive Float32
matrix transposes. The odd count leaves a transposed result, checked
element by element. Times include graph planning, dispatch and GPU
completion. The input upload and final readback are outside the timer.
Both variants reported zero host transfers during execution and identical
planned peak bytes. The plan counts inputs
through their last graph use. It excludes references held outside the graph
and Metal allocator overhead.

| Logical rows | Matrix | Strided ms | Tiled ms | Time saved | Planned peak bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 512 × 512 | 0.479 | 0.296 | 38.1% | 2,097,152 |
| 1 | 2,048 × 2,048 | 2.535 | 1.736 | 31.5% | 33,554,432 |
| 1 | 1,023 × 2,049 | 1.106 | 0.621 | 43.8% | 16,769,016 |
| 16 | 128 × 512 | 0.849 | 0.471 | 44.6% | 8,388,608 |
| 1 | 4,096 × 256 | 0.690 | 0.416 | 39.7% | 8,388,608 |
| 1 | 256 × 4,096 | 0.693 | 0.423 | 38.9% | 8,388,608 |

The [samples](../../benchmarks/performance/cross-platform/metal-transpose.csv)
store sorted nanoseconds per process after two warmups. Each median
combines 11 samples from each of four processes, reversing the binary
order each pair. To repeat on both revisions, also copy the benchmark
in tensor-engine-metal/tests/types.rs to the f76079d baseline.

```sh
cargo test --release --locked -p tensor-engine-metal --test types transpose_benchmark -- --ignored --nocapture
```

The separate tiled_permutations_preserve_every_bit test compares all ten
types against CPU results, including 31-, 32- and 33-element boundaries,
partial tiles, multiple logical rows and a four-axis permutation.

## Fusing transpose with MatMul on Metal

On the M4 Pro, the fused Float32 product removed every requested
transpose buffer in 36 resident cases. Median latency decreased in 29
cases. Across the 36 relative changes the median saving was 4.99%.
At 32 rows, transposing both operands for the 63 × 257 × 129 case
took 14.57% longer while saving 40.46% of live tensor bytes. The
selector recognizes layouts and has no latency model for this tradeoff.

The [complete comparison](../../benchmarks/performance/cross-platform/metal-transpose-product-summary.csv)
and [timings](../../benchmarks/performance/cross-platform/metal-transpose-product.csv)
cover left (L), right (R) and both (LR) operands. Each row computes
a logical M × K matrix times a shared K × N matrix. The table gives
separate → fused values. Each launch pair counts TE compute dispatches
plus MPS matrix multiplication encodes. MPS internal dispatches are
opaque. A zero TE count with one MPS encode still runs on the GPU.

| Rows | M × K × N | Side | Median µs | TE + MPS | Peak live bytes |
| ---: | --- | --- | ---: | --- | ---: |
| 1 | 8 × 17 × 9 | R | 128.8 → 136.0 | 2 + 0 → 1 + 0 | 2,056 → 1,444 |
| 1 | 128 × 512 × 64 | LR | 208.5 → 193.4 | 2 + 1 → 0 + 1 | 819,200 → 425,984 |
| 8 | 32 × 128 × 64 | R | 198.7 → 181.9 | 1 + 1 → 0 + 1 | 262,144 → 229,376 |
| 8 | 63 × 257 × 129 | LR | 220.5 → 174.2 | 2 + 1 → 1 + 0 | 1,561,512 → 910,788 |
| 32 | 128 × 512 × 64 | L | 310.6 → 250.9 | 1 + 1 → 1 + 0 | 17,956,864 → 9,568,256 |
| 32 | 63 × 257 × 129 | LR | 256.9 → 294.4 | 2 + 1 → 1 + 0 | 5,450,376 → 3,245,316 |

The maximum absolute difference between the two Metal paths was
1.20e-7 or less. Against CPU the maximum was below 3.58e-7.
Each case uses the same executable with fusion disabled and enabled,
alternating order in four pairs. Each variant has three warmups per
pair followed by 21 samples. Medians pool the 84 timed runs. Timings
include planning and GPU completion. Inputs are already resident and
only the final output is read back outside the timer. TE tracks the peak
bytes of live graph tensors, including inputs and output. Allocator
slack, threadgroup memory and MPS private storage are outside this metric.

Run on macOS with an Apple silicon GPU.

```sh
cargo test --release --locked -p tensor-engine-metal --test transpose_product measure -- --exact --ignored --nocapture
```

### Partial tiles in batched left transposes

The first #206 measurements above use 277ada6. In that revision a
single partial dimension switched the entire product from 32 × 32 to
16 × 16 tiles. At 63 × 257 × 129 each batch issued 36 tiles. Even
the final column required a 16-column product. The revised kernel
uses eight 32 × 32 tiles and two 32 × 8 strips. It groups batches at
the same output coordinates and stages both short K panels with one
SIMD-group barrier. Masked stores keep overlapping tiles from writing
the same element.

The [GPU command samples](../../benchmarks/performance/cross-platform/metal-transpose-product-gpu-edges.csv)
isolate this switch using LR and 32 rows. At 64 × 256 × 128 the
original GPU median was 62.2 µs. Reducing M by one raised it to
105.2 µs. Aligning only K at 63 × 256 × 129 still took 111.0 µs.
At 63 × 257 × 129 the revision reduced GPU time from 113.7 to
68.6 µs. These are separate profiling runs. The unchanged full-tile
control varied from 62.2 to 77.5 µs, so the timings cannot establish
an exact contribution for each change.

The [follow-up timings](../../benchmarks/performance/cross-platform/metal-transpose-product-edges.csv)
use the same wall-clock protocol for the four affected cases at
63 × 257 × 129. Changes are relative to the saved fused medians.
The last column is a paired control measured alongside the revision.

| Rows | Side | Saved separate µs | Saved fused µs | Revised fused µs | Change | Paired separate µs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | L | 215.1 | 193.4 | 170.9 | −11.60% | 207.0 |
| 8 | LR | 220.5 | 174.2 | 177.7 | +1.99% | 199.4 |
| 32 | L | 273.7 | 305.3 | 194.4 | −36.33% | 251.7 |
| 32 | LR | 256.9 | 294.4 | 205.6 | −30.14% | 265.4 |

All four fused results matched both the CPU and separate Metal outputs
exactly. Each used one TE dispatch and the same peak live tensor bytes
as before. For LR at 32 rows this preserves the 40.46% saving. On-chip
scratch per threadgroup grew from 2 KiB to 16 KiB for wide partial
tiles and 8 KiB for small partial tiles. Complete 32 × 32 tiles with
aligned K retain their original scratch-free path.

Run the GPU command test on both revisions using the updated test file.
Discard three warmups in each group of 24 GPU intervals.

```sh
cargo test --release --locked -p tensor-engine-metal --test transpose_product -- --exact measure_edges --ignored --nocapture
TE_METAL_TIMELINE=1 cargo test --release --locked -p tensor-engine-metal --test transpose_product -- --exact profile_edges --ignored --nocapture
```

## Metal fusion on the M4 Pro

The #180 build reused the saved inputs and #179 outputs from the
[C simulations](#c-simulation-results). Only Metal ran again. The absolute
difference was zero for every wind population at 32 checkpoints.

| Workload | Median ms, #179 → #180 | Time saved | Metal dispatches per run | Peak host bytes | Peak device bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wind | 149.64 → 58.20 | 61.11% | 36,864 → 5,888 | 56,623,104 | 4,227,076 → 4,521,984 |

The Mac CPU median was 128.72 ms. Timings exclude the warm-up loop.

Fusion can keep more input tensors live together. Peak device working
bytes grew by 6.98% for wind. These peaks exclude
compiled pipelines, driver allocations and pooled memory. A separate
[three-row test](../../tensor-engine-metal/tests/expression.rs) showed this
trade-off for a 17 × 35 weight matrix. Fusing bias and sigmoid, SiLU or
square reduced six, seven or three dispatches respectively to one. Keeping
the 35-element bias live during the product raised the peak from 3,004
to 3,144 bytes.

The [saved #179 dispatch counts](../../benchmarks/performance/cross-platform/metal-179-dispatches.csv)
and [new trace](../../benchmarks/performance/cross-platform/metal-fused-dispatches.txt)
count calls to the Metal compute dispatch helpers. Wind went from 144
to 23 per step. Counts exclude internal Metal Performance Shaders commands.
See [raw timings](../../benchmarks/performance/cross-platform/metal-fused-times.csv)
and the [comparison](../../benchmarks/performance/cross-platform/metal-fusion.csv).

### Repeat the Metal comparison

Preserve the #179 files `mac-metal.bin` and `mac-metal.npz` in a separate
directory before running the new code. Keep the original fixture files
in `target/simulations`. The [comparison script](../../benchmarks/performance/cross-platform/metal_fusion.py)
uses committed #179 times and counters and reads the numerical outputs
from both directories.

```sh
cargo build --release --locked -p tensor-engine --features metal
scripts=benchmarks/performance/cross-platform
TE_METAL_TRACE=1 python3 "$scripts/simulations.py" measure metal 2>target/metal-trace.log
python3 "$scripts/metal_fusion.py" target/baseline179 target/simulations target/metal-trace.log
```

## Metal plan reuse

On the same M4 Pro, #181 reused the #180 fixtures, saved outputs and
[timings](../../benchmarks/performance/cross-platform/metal-fused-times.csv).
All 32 wind checkpoints matched bit for bit.

| Trajectory | #180 median | #181 median | Time saved | Dispatches in either version |
| --- | ---: | ---: | ---: | ---: |
| Wind, 256 steps | 58.20 ms | 55.27 ms | 5.04% | 5,888 |

The ten warm wind timings ranged from 56.60–67.08 ms in #180 and
54.24–61.58 ms in #181. Their overlap makes the small median gain
less conclusive.

| Trajectory | Upload bytes | Readback bytes | Peak live Metal graph bytes | Peak TE call host / device bytes |
| --- | ---: | ---: | ---: | ---: |
| Wind, both | 884,736 | 28,311,552 | 5,406,756 | 56,623,104 / 4,521,984 |

Metal uses unified memory. Transfers count explicit graph payload copies
at upload and readback, excluding shader arguments and internal GPU traffic.

In #181 the Metal C adapter cached one plan per model. The runtime rebinds
fusion, storage and last-use tables to the current resolved graph and
validates new inputs. It checks graph identity, descriptors, row count,
constant flags, output residency, conversion support and budget. Device
buffers and weight validity are checked on each call. The wind tunnel
reused 2,815 of 2,816 plans including warm-up.

## Metal transfer overlap

On the M4 Pro, #182 matched #181 bit for bit at all 32 wind checkpoints.
The tables use the [saved #181 timings](../../benchmarks/performance/cross-platform/metal-resident-times.csv)
and [new #182 timings](../../benchmarks/performance/cross-platform/metal-overlap-times.csv).

| Trajectory | #181 median | #182 median | Time saved | #181 overlap | #182 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wind, 256 steps | 55.266 ms | 51.274 ms | 7.22% | 0.00% | 22.81% |

Both revisions copied the same bytes per trajectory and reached the
same peaks. As in [the previous measurement](#metal-plan-reuse),
live storage counts the logical sizes of active Metal graph buffers.
Call peaks exclude the caller, pooled capacity and returned tensors.

| Trajectory | Upload bytes | Readback bytes | Peak live graph bytes | Peak call host / device bytes | Dispatches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wind | 884,736 | 28,311,552 | 5,406,756 | 56,623,104 / 4,521,984 | 5,888 |

Wind queues a checkpoint copy every eight steps. The following step
submits GPU work before the CPU copies the previous immutable result.
A fence protects the destination before a resize, cancellation or export.
The final checkpoint completes at export.

### Interpreting the trace

Metal uses unified memory. Overlap is the intersection of host copy
intervals with GPU command-buffer execution intervals divided by the
union of host copy intervals. An upload includes obtaining or creating
the shared buffer. A readback measures the payload copy. Shader arguments,
host-only copies, queue wait time and command encoding are excluded.
The GPU intervals use Metal GPUStartTime and GPUEndTime on the same
uptime clock as the host. These intervals can include gaps within a
command buffer. The percentage measures how much transfer time coincides
with GPU work. It does not measure GPU utilization.

The [interval summary](../../benchmarks/performance/cross-platform/metal-overlap.csv)
covers ten warm wind runs per revision. A diagnostic build of bbc53b0
added timing probes to #181. Readback overlap increased from zero to
23.66%. The initial upload precedes all computation.

Only 0.109 ms of copying per run coincided with GPU computation in #182.
This accounts for only part of the difference in median times. The timing
ranges overlap across
revisions. Treat the time differences as observations across separate
runs. The [device counters](../../benchmarks/performance/cross-platform/metal-overlap-trace.txt)
come from timing runs with interval tracing disabled.

Recompute the percentages from the compressed traces with the
[interval analyzer](../../benchmarks/performance/cross-platform/metal_overlap.py).

```sh
scripts=benchmarks/performance/cross-platform
python3 "$scripts/metal_overlap.py" "$scripts/metal-intervals" 181 182
```

Set `TE_METAL_TIMELINE=1` to collect intervals on stderr. Model release
flushes the trace on the calling thread.

## Backend preflight

At #183, the [same C program](../../tensor-engine/tests/c/preflight.c) ran against
the selected M4 Pro Metal device and the RTX 4070 Ti SUPER on black.
It inspected descriptors with null data pointers before supplying real
inputs. Each row below gives the execution order and upload / download
bytes including final exports for one 2 × 2 tensor.

| Graph | [Metal](../../benchmarks/performance/cross-platform/preflight-metal.csv) | [CUDA](../../benchmarks/performance/cross-platform/preflight-cuda.csv) |
| --- | --- | --- |
| Float64 transpose | GPU, 32 / 32 | GPU, 32 / 32 |
| Float64 transpose, add, transpose | GPU → CPU → GPU, 64 / 64 | GPU → GPU → GPU, 32 / 32 |
| Float32 → Float64 → Float32 | CPU → CPU, 0 / 0 | GPU → GPU, 16 / 16 |
| Float32 cube, fused | GPU, 16 / 16 | GPU, 16 / 16 |
| Float32 square, 32-byte budget | GPU, 16 / 16 | GPU, 16 / 16 |
| Float32 square, 31-byte budget | CPU, 0 / 0 | CPU, 0 / 0 |

The transpose preserved a NaN payload, negative zero, a subnormal and
negative infinity bit for bit. Every result and device peak matched the
fixture. CPU steps on Metal were required for arithmetic and conversions
involving Float64. The one-byte shortfall triggered a budget fallback on
both GPUs. Strict calls rejected all fallback cases with untouched outputs.

The [Rust hardware tests](../../tensor-engine/tests/gpu_graph.rs) compared
the three-step plan with actual per-operation placement and transfers.
A separate branch with a late budget failure submitted zero kernels,
uploads and downloads in strict mode. Permissive execution matched
the predicted spill and reload counts. See [backend planning](../backends.md#check-placement-before-execution)
for the supported execution mode.

## Large top-k

The [boundary results](../../benchmarks/performance/cross-platform/top-k.csv)
cover 12 combinations of last-axis length and k. Each graph requests one
output, either values or UInt32 indices. We ran two logical rows with two
lines each under a 16 MiB budget. The CPU reference and device session
produced identical bytes in every case. Each profile contained one
operation, with zero rows assigned to CPU co-execution.

| Host | Input | GPU steps | CPU steps |
| --- | --- | ---: | ---: |
| M4 Pro, Metal | Float32 | 24 | 0 |
| M4 Pro, Metal | Float64 | 0 | 24 |
| black, RTX 4070 Ti SUPER, CUDA | Float32 | 24 | 0 |
| black, RTX 4070 Ti SUPER, CUDA | Float64 | 24 | 0 |

At length 2,049 and k = 65, both outputs ran on Metal for Float32
and on CUDA for both precisions. The test also exercises k = 64,
length 2,048, a one-element tail containing the maximum, a full sort,
and a length of 8,193. One line has identical values throughout.
Others contain ties across tiles, signed zeros, infinities, subnormals,
NaNs and two Float64 numbers that round to the same Float32.

The [238-case rerun](../../benchmarks/performance/cross-platform/placement-184.csv)
moved four CPU steps to CUDA and two to Metal. Metal still uses the CPU
for Float64 top-k, including index outputs.

```sh
cargo test --release --locked -p tensor-engine-metal --test types large_top_k -- --nocapture
cargo test --release --locked -p tensor-engine-cuda --test types large_top_k -- --ignored --nocapture
```

## Metal column codecs

The [M4 Pro results](../../benchmarks/performance/cross-platform/metal-codecs.csv)
compare each decoded byte with CPU output. The four summary fields match
both CPU reduction of the compressed block and reduction of the plain bytes.
The 334 original ClickHouse blocks also matched their saved hashes.

| Input | Blocks | Exact decode | Exact summary |
| --- | ---: | ---: | ---: |
| ClickHouse T64, byte and bit layouts | 316 | 316 | 316 |
| ClickHouse ALP and ALP-RD, including raw vectors | 18 | 18 | 18 |
| T64 with three leading bytes of an incomplete value | 88 | 88 | 88 |
| ALP with 1,023 values and varying decimal scales | 29 | 29 | 29 |
| ALP exceptions, including repeated positions and all-NaN vectors | 6 | 6 | 6 |

**Placement.** The CPU parses headers and validates lengths and exception
positions. Metal reconstructs the values, applies exceptions and computes
extrema and counts. For every nonempty block the test checked the change
in `Device::dispatch_count` and waited for command completion. Decoding
used one dispatch. Direct reduction used two, including the final merge,
without materializing a decoded column. Neither API falls back to CPU.
An empty block needs no dispatch. The tests also reject truncated payloads,
out-of-range exception positions and invalid dictionary indices.

**Precision.** Metal has no native double arithmetic. For decimal ALP,
every nonzero intermediate fits the normal range of binary64 and the
final magnitude fits the normal range of binary32. Metal rounds the
signed integer to 53 significant bits, multiplies 53-bit significands
using 32-bit limbs, and rounds the 106-bit product to nearest with ties
to even after each of the two scale operations. Float32 output gets a
final rounding to 24 bits. This implements the bounded ALP calculation.
The [software Float64 implementation](#software-float64-on-metal) extends
this approach to graph arithmetic.

Raw values, dictionary entries and exceptions retain their original bits,
including subnormals and NaN payloads. The reduction skips NaNs, orders
negative zero before positive zero and counts neither as nonzero.
T64 comparison uses the requested integer signedness without a float cast.

```sh
cargo test --release --locked -p tensor-engine-metal --test codec -- --nocapture --test-threads=1
```

## Software Float64 on Metal

The M4 Pro ran 36 cases across four square sizes. Every measured output
matched CPU bit for bit. CPU was faster in every case, including the
largest matrix product. See the [complete results](../../benchmarks/performance/cross-platform/metal-f64.csv).

| Square MatMul | CPU ms | Metal ms | Upload | Download |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.006 | 0.309 | 16 KiB | 8 KiB |
| 128 | 0.185 | 2.031 | 256 KiB | 128 KiB |
| 256 | 1.324 | 4.318 | 1 MiB | 512 KiB |
| 512 | 10.283 | 19.286 | 4 MiB | 2 MiB |

For 512 × 512 inputs, addition, subtraction and multiplication each
took 68–69 µs on CPU and 309–311 µs on Metal. A row sum took 29 µs
on CPU and 426 µs on Metal. The sum uploaded 2 MiB and returned 4 KiB.
Multiplication followed by a row sum uploaded 4 MiB and returned 4 KiB,
keeping the intermediate product on device.

**Method.** One profiled warm-up checked placement and zero CPU rows.
The median of 11 alternating CPU and Metal calls includes host inputs,
synchronization and host outputs. Graph resolution and device creation
are outside the timer. CPU has zero device transfers. Metal counts logical
bytes copied through shared buffers on unified memory. These counts do
not measure physical memory traffic. The [C preflight rerun](../../benchmarks/performance/cross-platform/preflight-metal-186.csv)
kept transpose → add → transpose on GPU. Upload and download each fell
from 64 to 32 bytes compared with #183.

**Precision.** The shader aligns integer significands, tracks discarded bits
and rounds to nearest with ties to even. Matrix products retain all 106
product bits until addition to match the single rounding of CPU FMA.
Contiguous reductions use the CPU's lane order. The tests also compare
65,936 operand pairs per binary operation and 16,384 dot products
against `f64::mul_add`, including cancellation, overflow and subnormals.
The edge tests accept any NaN payload. Other CPUs can use different
accumulation orders. Float64 conversions, top-k and transcendental functions
still require CPU fallback on Metal.

```sh
cargo test --release --locked -p tensor-engine-metal --test double -- --include-ignored --nocapture --test-threads=1
```

## Automatic Float64 placement

The [51 cases](../../benchmarks/performance/cross-platform/metal-f64-placement.csv)
record actual CPU (C) and Metal (G) steps in execution order. The first
36 reuse [#186](../../benchmarks/performance/cross-platform/metal-f64.csv)
as the baseline. We measured the other 15 with both capacity-based and
automatic sessions because #186 has no matching graph or shape.

All 36 matched cases selected CPU and ran faster than the saved Metal
calls. Logical transfers fell from 49,729,792 bytes across one call per
case to zero. The median ratio of saved Metal time to automatic time was
22.28. This compares against forced GPU placement. The model uses the
saved CPU times for matching individual operations, so these shapes
are part of its calibration set.

| Graph | Baseline ms | Automatic ms | Automatic steps | Upload / download |
| --- | ---: | ---: | --- | --- |
| MatMul 128 × 128 × 128 | 2.031 | 0.177 | C | 0 / 0 |
| MatMul 256 × 256 × 256 | 4.318 | 1.567 | C | 0 / 0 |
| MatMul 512 × 512 × 512 | 19.286 | 10.325 | C | 0 / 0 |
| MatMul 96 × 384 × 192 | 1.614 | 0.594 | C | 0 / 0 |
| MatMul 768 × 128 × 256 | 3.748 | 1.947 | C | 0 / 0 |
| Branch and row sum, 512² | 0.549 | 0.242 | CCCC | 0 / 0 |
| Branch and row sum, 1024² | 1.270 | 1.066 | GGGC | 16 MiB / 8 MiB |
| Branch and row sum, 2048² | 3.628 | 3.625 | GGGG | 64 MiB / 16 KiB |

All six rectangular products moved to CPU. The two rectangular shapes
in the table were withheld from calibration. The branching graph computes
`(reduce_sum (mul (add x y) (sub x y)) 1)`. At 1024², downloading an
8 MiB intermediate instead of an 8 KiB result let the CPU perform the
row sum. The call took 16.1% less time. At 2048² the intermediate would
occupy 32 MiB, so all steps stayed on Metal.

Two of the nine additional compound graphs slowed down. Both retained
their original GPU placement. The 2048² three-step branch rose from
3.934 to 4.070 ms (+3.44%) and the 1024² five-step chain rose from
1.139 to 1.141 ms (+0.16%). These wall times include planning and
run-to-run variation. They do not isolate the cost of planning.

### Measure and reproduce

The [M4 Pro profile](../../tensor-engine-metal/src/m4-pro-f64.csv) contains
82 operation samples, 11 directional copy pairs and one wait estimate.
Resident cost is the median time for eight queued dispatches followed by
completion, divided by eight. The additional synchronous wait is estimated
from a single scalar add minus its amortized time. Copies use idle shared
buffers. Transfers are logical bytes on unified memory.

The comparison uses a 512 MiB budget, one profiled call to inspect
placement and 11 timed calls after warm-up. Each median includes planning
and final host export. Unprofiled transfer totals must agree with the
profile. All outputs passed the CPU comparison within
`1e-12 × (1 + abs(reference))`.

```sh
cargo test --release --locked -p tensor-engine-metal --test placement compare -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test placement calibrate -- --ignored --nocapture
```

The calibration command prints candidate rows prefixed with `cal,`.
It leaves the compiled profile unchanged. To update it, review the
measurements, remove the prefix and replace the rows below the CSV
header before rebuilding. Use the [runtime cost API](../../tensor-engine-runtime/docs/memory-management.md#cost-based-placement)
for other machines.

## Resident Granite on Metal

On an Apple M4 Pro, Granite 3.1 1B A400M Instruct Q8_0 produced the same
greedy token IDs as the CPU graph in 68 of 68 comparisons. Each fresh
process ran one prompt followed by 16 single-token calls with fixed inputs
so that both engines saw identical prefixes. Times exclude loading and
compilation. These are single runs. The CPU graph uses the same GGUF
expanded to Float32. Metal reads signed codes and half scales directly,
with Float32 normalization, routing and accumulation.

| Prompt | Prefill CPU / Metal (tok/s) | Decode CPU / Metal (tok/s) | Peak CPU / Metal (GiB) | Metal input / output (bytes) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 21.94 / 361.67 | 13.84 / 77.36 | 4.991 / 1.419 | 844 / 68 |
| 128 | 28.24 / 587.81 | 12.95 / 67.88 | 5.024 / 1.436 | 2,404 / 68 |
| 512 | 29.17 / 478.44 | 12.85 / 51.32 | 5.149 / 1.507 | 8,644 / 68 |
| 1024 | 28.57 / 333.96 | 11.81 / 36.35 | 5.420 / 1.615 | 16,964 / 68 |

Peak is the process footprint from `/usr/bin/time -l`, including model
initialization. The exporter runs separately. The Metal buffer total in
the [raw results](../../benchmarks/performance/cross-platform/metal-granite.csv)
is part of unified memory. Each process loads 1,420,500,160 weight bytes
into shared Metal buffers once. The table counts subsequent logical writes
of tokens, positions, last-row indices and page metadata, and reads of
predicted IDs. It excludes dispatch constants and driver traffic. CPU-only
runs have zero GPU transfers. Each Metal run issued 6,188 dispatches with
no CPU tensor operations or KV readback. Attention scans the entire causal
prefix, so longer contexts increase decode work.

The integration test mixes a decode with a new prompt, exhausts three pages,
cancels a request and retries with recycled storage. Predictions match
isolated requests. Cancellation takes effect between batches.

To reproduce, set `MODEL` to the GGUF with SHA-256
`087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8`.

```sh
benchmarks/performance/cross-platform/metal-granite.sh "$MODEL" > results.csv
uv run --with gguf tensor-engine-llm/examples/granite/export.py "$MODEL" granite-q8 --q8
GRANITE_Q8=granite-q8 cargo test --release -p tensor-engine-llm --features metal --test metal_granite -- --ignored
```
