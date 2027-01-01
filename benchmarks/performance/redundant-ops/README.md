# Eliminate redundant graph operations

[Results](results.csv) compare the original graph with the output of
`ResolvedGraph::optimized()` on the M4 Pro and RTX 4070 Ti SUPER.
The [test](../../../tensor-engine/tests/redundant_ops.rs) runs one, eight
and four logical rows with per-row matrices of 7×17, 64×65 and 256×512
elements respectively. Each row shares a length-N weight vector where used.

| Graph | Change | Kernels per call | Large peak bytes before → after |
| --- | --- | ---: | ---: |
| branch | Reuse the sum and its absolute value in two branches | 5 → 3 | 6,293,504 → 4,196,352 |
| multiple | Reuse one product in three outputs, including an absolute value | 4 → 2 | 8,390,656 → 4,196,352 |
| inverse | Cancel consecutive inverse transposes before an absolute value | 3 → 1 | 4,194,304 → 4,194,304 |
| control | Independent sum and product | 2 → 2 | 6,293,504 → 6,293,504 |

Both devices returned the same ordered values as the original CPU graph
across all 12 cases. Comparisons use exact bits including zero signs and
infinities, accepting any NaN in place of a NaN. Separate IR tests verify
NaN literal payloads. With the rewrite, all nine graphs containing redundancy
had lower median latency on each GPU. The unchanged control varied by up
to 2.9% on Metal and 0.42% on CUDA. Small timing differences need caution.

The timer covers synchronous session execution with uploads and readback.
Graph resolution and optimization occur once outside the timer. The test
alternates which mode runs first and records the median of 31 calls after
three warmups per mode. Device peak and logical transfer bytes come from
the session. Peak excludes host buffers and driver overhead. The multiple
output case downloads a repeated value once and copies it for the caller.
That host work is included in the time.

The first warmup checks device placement and counts unfused steps. Each
measured operation dispatches one kernel. The Metal dispatch counter
verifies every call. An independent [Nsight Systems summary](nsys.csv)
recorded 1,326 elementwise and 918 strided CUDA kernels, matching
22 launches per pair of graph suites × 3 shapes × 34 repetitions.
The trace run is excluded from latency results.

## Reproduce

Run on the respective hosts from the repository root. The black wrapper
pins the host thread to P-core CPU 8.

```sh
cargo test --release --locked -p tensor-engine --features metal --test redundant_ops -- --ignored --nocapture --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test redundant_ops -- --ignored --nocapture --test-threads=1
```

On black, set TEST_BINARY to the executable printed by Cargo.

```sh
benchmarks/performance/on-black nsys profile -t cuda --sample=none --cpuctxsw=none --output=trace242 "$TEST_BINARY" --ignored --test-threads=1
nsys stats --report cuda_gpu_kern_sum --format csv trace242.nsys-rep
```
