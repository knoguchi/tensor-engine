# Metal component measurements

M4 Pro, release builds. Each isolated change was measured against the
pre-change implementation. These are component medians, with no claim
about end-to-end throughput. Run one filter at a time, outside other GPU work.

| Probe | Before µs | After µs | Scope |
| --- | ---: | ---: | --- |
| [W × x](gemv-results.csv), 1024² | 16.70 | 10.80 | Per product in a chain of 32 |
| x × Wᵀ, 1024² | 32.00 | 10.65 | Per product |
| x × Wᵀ, 1024 × 4096 | 57.23 | 58.37 | Per product |
| [Flat Gather](gather-component.csv), 4096 elements | 182.21 | 166.69 | 32 dependent reads |
| Flat Gather, 221184 elements | 556.10 | 268.52 | 32 dependent reads |
| [Queue completion](queue_runs.csv), 257 adds | 563.85 | 568.15 | Submission and completion |
| [Readback registration](readback_runs.csv), 1024 requests | 152.10 | 33.67 | Registration and early waits |

The projection test alternates five pairs, each with five warm-ups and 31
samples. Ten of twelve medians improved. The 37 × 65 forward and 1024 × 4096
transposed products took 1.0% and 2.0% longer. The SIMD reduction can change
rounding relative to the old transposed path. Gather and queue tests use eight
pairs. Gather preserves payload bits and checks invalid indices. Waiting on
the last command reduced completion waits from 4343 to 303 in a separate
trace of 101 repetitions of 8/65/257 additions. Elapsed time was nearly flat
for 65 and 257. The readback test includes immediate waits for every third request.
It excludes the final drain of deferred copies.

```sh
cargo test --release --locked -p tensor-engine-metal --lib resident_gemv -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test flat_gather -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test queue_completion -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test queue_readbacks -- --ignored --nocapture
```

## Resident graph buffers

The [alternating-shape benchmark](resident-pool.csv) uses independent
Float32 additions at 4,096, 24,576 and 221,184 elements. Each cycle submits
and finishes each shape once. Validation reads every result after the timer.
Six pairs alternate policy order. Each median covers 31 cycles after three
warm-ups. Both variants recorded 93 plan hits per measured run.

| Pool policy | Median cycle µs | New allocations | Reuses | End capacity | Peak capacity |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0, trim unused each finish | 431.81 | 186 | 0 | 1,867,776 B | 1,982,464 B |
| 1, retain within 4 MiB | 325.15 | 0 | 186 | 1,998,848 B | 1,998,848 B |

Policy 0 uses an unlimited logical budget, which disables persistent
retention. No weights are cached in this probe. Policy 1 retains 128 KiB
more at the end and raises peak capacity by 16 KiB. Time fell 24.7%.
These are sums of Metal graph buffer lengths. Driver allocation overhead
and resources retained solely by submitted commands are outside the pool.

For finite budgets and a nonzero plan capacity, Metal keeps free buffers
across graph boundaries. It evicts the largest idle allocations when
more space is needed. Views keep their original root alive. A lower budget
releases idle capacity immediately, leaving outstanding users intact.
The device still checks queue completion before host writes. The pool
does not guarantee fixed addresses or replay GPU commands.

## Fused neighbor reads

A [three-point stencil](stencil-component.csv) reads west and east
neighbors from two UInt32 index vectors. A single Metal expression now
checks both indices and evaluates the difference in one dispatch. The
control uses two Gather calls and a map. The optimization covers a
single logical row with aligned, full-length one-dimensional Float32
reads. Partial, shared or exported gathers stay materialized.

| Elements | Three dispatches µs | One dispatch µs |
| ---: | ---: | ---: |
| 4,096 | 120.88 | 108.52 |
| 221,184 | 119.73 | 112.44 |
| 1,048,576 | 207.94 | 136.65 |

Eight paired rounds used 101 timed samples each. Results matched the CPU
bit for bit. The invalid-index test retries with a corrected map.

## Ordered rank-one scan

[Scan measurements](scan.csv) compare one submission per step with one
submission for the entire sequence. Both paths wait once. Eight independent
128 × 128 Float32 states stay on the device. Each step decays its state,
computes a rank-one correction using a key and target, then projects the
new state onto a query. The kernel returns the final state and every
projection. It preserves temporal dependencies.

| Steps | Separate submissions µs | One scan µs |
| ---: | ---: | ---: |
| 1 | 131.08 | 129.21 |
| 8 | 187.04 | 142.79 |
| 32 | 353.00 | 231.17 |
| 128 | 961.92 | 434.75 |

These are 31-sample medians. Maximum absolute error against the CPU was
1.05e-7. The explicit Metal API requires 32 SIMD lanes and 1–128 state
rows. See [automatic recognition in resident graphs](automatic-scan/README.md) for end-to-end Qwen4 results.

```sh
for probe in resident_pool stencil rank_one_scan rms_norm; do
    cargo test --release --locked -p tensor-engine-metal --test "$probe" -- --ignored --nocapture
done
```

## Reduction and normalization

[RMSNorm](rms-results.csv) combines the final-axis sum of squares, scalar
scale and epsilon, inverse square root, normalization and weight into one
Metal dispatch for eligible Float32 expressions wider than one 256-thread
group. Both a shared weight vector and per-row weights are supported.
The control runs a reduction followed by a map.

| Lines × width | Logical rows | Before µs | After µs | Dispatches |
| --- | ---: | ---: | ---: | ---: |
| 1 × 1024 | 1 | 162.92 | 123.54 | 2 → 1 |
| 32 × 1024 | 1 | 167.58 | 126.17 | 2 → 1 |
| 128 × 1024 | 1 | 186.58 | 150.88 | 2 → 1 |
| 8 × 1025 | 4 | 273.96 | 115.00 | 2 → 1 |
| 8 × 128 | 1 | 111.29 | 112.33 | 2 → 2 |
| 1024 × 128 | 1 | 118.38 | 130.96 | 2 → 2 |

Five alternating pairs used five warm-ups and 31 timed trials per case.
The fused cases had a maximum absolute error of 4.77e-7 against the
Float64 reference rounded to Float32. Both width-128 controls retained
the original kernels. Wall time increased by 0.9% and 10.6% respectively.
[Separate GPU traces](rms-timeline.csv) showed 18.79 → 18.75 µs and
38.00 → 37.38 µs, so these wall-time increases did not reproduce in
GPU execution time.

See the [combined Metal workload measurements](a8c4b42/README.md) for the application-level comparison.
