# Scatter and scatter-add

[Measurements](results.csv) cover an Apple M4 Pro and an RTX 4070 Ti SUPER
on black with the host pinned to P-core CPU 8. Both GPUs produced bitwise
identical results to their local CPUs in every case. All 14 runs per case
were repeatable. The CPU was faster for all eight synchronous calls on
both machines. These measurements include transfers and do not estimate
the cost of a scatter inside a larger GPU-resident graph.

## Method

The [test](../../../tensor-engine/tests/scatter.rs) uses one vector of
UInt32 indices to update Float32 slices. Both operators skip invalid indices.
Scatter replaces each slice with the last matching update. Scatter-add adds
each match to the running value in source order. The four-element example
includes a rounding-sensitive collision, the first invalid index and UInt32 MAX.
The remaining shapes cover the first, middle and last axis with both shared
and per-row indices.

The CPU copies each base and applies updates in order. Each GPU thread owns
one output element and scans the index vector. This avoids atomic writes and
extra device buffers, but work scales with output size times index count.
Long index vectors can be expensive even with few collisions.

Each time is the median of 11 calls following three warmups. Graph resolution,
data generation and result comparisons are outside the timer. The first GPU
profile checks placement. Each call uploads the base, indices and updates and
downloads the output. Shared indices are uploaded once per call. Metal byte
counts describe logical transfers on unified memory. The CPU has no device
transfers.

CPU peak bytes include input and output tensors plus tracked host scratch.
GPU peak bytes count device allocations tracked by the session. In all cases
both peaks equal the sum of tensor sizes. Process overhead, driver caches and
the host staging area for GPU calls are excluded.

## Reproduce

Run each command on its corresponding host from the repository root.

```sh
cargo test --release --locked -p tensor-engine --features metal --test scatter -- --ignored --nocapture --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test scatter -- --ignored --nocapture --test-threads=1
```
