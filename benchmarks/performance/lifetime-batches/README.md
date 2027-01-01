# Derive batch stages from graph lifetimes and reuse programs across alternating shapes

## Alternating projections

The [test](../../../tensor-engine/tests/resident_batches.rs) alternates
64 × 64 and 256 × 256 weights under one graph ID. Each submission
projects 32 rows through the same weight twice, concatenates them in
the requested order, then adds the original input. The control uses
the ordinary resident pipeline with expression fusion. The other modes
also enable batch stages with a 64 MiB or 16 KiB workspace allowance.
All three have a 64 MiB device budget.

Warm medians in microseconds cover submission through GPU completion.
Speedup compares the control with the larger workspace.

| Device | Rows | K | Control | 64 MiB | 16 KiB | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4 Pro | Forward | 64 | 1,471.7 | 375.3 | 375.5 | 3.92× |
| M4 Pro | Forward | 256 | 2,865.4 | 402.4 | 766.1 | 7.12× |
| M4 Pro | Reverse | 64 | 778.0 | 407.5 | 335.9 | 1.91× |
| M4 Pro | Reverse | 256 | 2,804.3 | 439.4 | 633.7 | 6.38× |
| RTX 4070 Ti SUPER | Forward | 64 | 247.6 | 69.6 | 69.5 | 3.56× |
| RTX 4070 Ti SUPER | Forward | 256 | 246.3 | 75.0 | 93.0 | 3.28× |
| RTX 4070 Ti SUPER | Reverse | 64 | 245.4 | 122.5 | 122.3 | 2.00× |
| RTX 4070 Ti SUPER | Reverse | 256 | 246.3 | 128.2 | 145.6 | 1.92× |

Each mode rotates through 13 shape pairs, excluding the first two
pairs from timing. The [medians and counters](batches.csv) include
the cumulative counters after calls 25 and 26. Workspace mode 0 is
the original pipeline. Both enabled modes built two variants and hit
24 times. K=64 picked the same width for both allowances. Its timing
spread illustrates variability between measurements of the same plan.
The benchmark measures the combined change, including program reuse.

All values matched an independent scalar CPU reference exactly on
these dyadic fixtures. GPU inputs were already resident. Upload and
download counters were zero during execution. Validation downloads
and graph construction were outside timing.

## Storage and pressure

The runtime charges each storage owner through the last use of all
its views. It scores candidate widths in bytes, subtracting extra
concat traffic and increased peak live storage from avoided reads
of right operands. This is an estimate of logical traffic. Hardware
cache hits and kernel throughput are outside the estimate.

| K | Mode | Width | Products | Matrix reuses | Peak TE bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Control | 1 | 64 | 0 | 33,024 |
| 64 | Both allowances | 32 | 2 | 1 | 40,960 |
| 256 | Control | 1 | 64 | 0 | 328,704 |
| 256 | 64 MiB | 32 | 2 | 1 | 360,448 |
| 256 | 16 KiB | 8 | 8 | 4 | 335,872 |

Both devices recorded the same peaks. Forward rows required no packing.
Reversing them packed 8,192 or 32,768 bytes of payload for the first
projection. The second projection always reused the preceding matrix.
Products count graph operations, not hardware launches.

A separate [device budget test](budget.csv) kept the workspace allowance
at 64 MiB and reduced the device budget to 336 KiB for K=256. Both
devices selected width 16 and peaked at 344,064 bytes without host
transfers. Returning to the original budget hit the cached variant.
Setting the workspace to zero restored individual products and evicted
the least recently used entry in the two-slot cache. Revisiting the
smaller budget rebuilt that entry.

## Fixed loop

The [loop test](../../../tensor-engine/tests/resident_loop_stages.rs)
compares eight queued one-step graphs against a single resident
submission. Both paths use the same pipeline and one final wait.
The control has one cache slot per step and no independent projections
within a step. Only the combined graph can replace eight products with
one. The ordered prefix additions still depend on their predecessors.
Two initial states alternate. All six sampled outputs at steps 3, 6
and 8 matched the analytical result. A conditional exit declined the
rewrite. The [11-trial medians](loop.csv) after two warmups went from
643.3 to 257.7 µs on Metal and 57.3 to 19.5 µs on CUDA.

## Reproduce

Run on the M4 Pro and on black with P-core 8 respectively.

```sh
cargo test --release --locked -p tensor-engine --features metal \
  --test resident_batches --test resident_loop_stages -- --ignored --nocapture --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda \
  --test resident_batches --test resident_loop_stages -- --ignored --nocapture --test-threads=1
```
