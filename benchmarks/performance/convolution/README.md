# Float32 convolution

[Results](results.csv) compare each GPU with the direct scalar CPU reference
on the same host. The Apple M4 Pro runs Metal. The RTX 4070 Ti SUPER runs
CUDA on black with the host thread pinned to P-core CPU 8.

Both GPUs ran all eight graphs without CPU fallback. Maximum absolute error
was 8.35e-7 or less and maximum relative L2 error was below 1.29e-7. The
smallest image ran faster on CPU. Both GPUs won the other seven comparisons.

## Reproduce

Run the [hardware tests](../../../tensor-engine/tests/conv2d.rs) on the
respective hosts from the repository root.

```sh
cargo test --release --locked -p tensor-engine --features metal --test conv2d -- --ignored --nocapture --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test conv2d -- --ignored --nocapture --test-threads=1
```

Each time is the median of 11 synchronous calls after three warmups.
Graph resolution and deterministic input generation are outside the timer.
Each GPU call uploads the input and filter and downloads the output.
Metal reports logical bytes on unified memory. CPU execution has no device
transfers. The first GPU call checks device placement. Every output must
satisfy `abs(gpu - cpu) <= 1e-5 + 1e-5 * abs(cpu)`. A separate test checks
shared input, per-row filters and skipped padding with NaN and infinity.

The CPU peak counts input, filter and output bytes plus tracked host scratch.
The GPU peak counts session device allocations. These figures exclude process
overhead, host staging for the GPU and driver caches. The device budget is
exactly the sum of the three tensor sizes. Direct kernels avoid allocating
a matrix of image patches.

## Cases

Shapes in the CSV are per logical row. Filters are shared except for
`groups`. Padding order is top, bottom, left, right. Pairs are height, width.

| Case | Padding | Stride | Dilation | Groups |
| --- | --- | --- | --- | ---: |
| tiny, point | 0 | 1 | 1 | 1 |
| local, large | 1 | 1 | 1 | 1 |
| wide | 2 | 1 | 1 | 1 |
| images | 1,2,0,1 | 2,1 | 2,1 | 1 |
| groups | 2,1,1,2 | 1,2 | 1,2 | 4 |
| depthwise | 2 | 1 | 1 | 16 |
