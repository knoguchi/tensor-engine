# CUDA host graph strategy selection

The CUDA C ABI evaluates measured alternatives after it admits the query
to a worker. A profile matches the resolved graph, row count, available
working storage and shared input residency. It includes warm latency,
p95, setup cost and peak working storage. At the observed reuse count the
planner chooses the lowest eligible amortized latency. A candidate must
fit the working budget and have a measured p95 at or below the incumbent.
Individual kernels and regions still check their backend preconditions.

## Reproduce

Use an isolated CUDA build and a privately relinked ClickHouse binary.
Build the benchmark C driver and ClickHouse as in [the placement test](planner.md),
applying `strategy-trace.patch` instead of the placement patch. Use a fresh
results directory and run `strategy-bench.sh calibrate`, then
`strategy-bench.sh compare`. The first command measures fixed alternatives
and generates the machine-specific profile. The second runs fresh processes
with the resulting profile and saves the per-mode summary. On black, both
drivers use logical CPUs 0–15, the eight P cores with SMT.

## Results

Black, GeForce RTX 4070 Ti SUPER. Both APIs evaluated the same Float32
graphs and checked the output checksum on each call. The dense graph uses
32 products and a cached 512 × 512 weight. Dense runs sampled each
configuration for 6 s and reused [the saved #275 baseline](planner.csv).

| API | Concurrent queries | #275 mean (ms) | #276 mean (ms) | #275 / #276 p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| TE C ABI | 1 | 1.272 | 1.273 | 1.303 / 1.310 |
| TE C ABI | 2 | 1.837 | 1.838 | 1.873 / 1.880 |
| ClickHouse | 1 | 2.063 | 2.018 | 2.144 / 2.126 |
| ClickHouse | 2 | 2.771 | 2.696 | 2.976 / 2.961 |

Each dense request transferred 2 MiB to the GPU and 2 MiB back in both
revisions. Per-process NVML peak was 274 MiB across all runs. The sampled
process figure includes CUDA context and allocator overhead. TE's logical
working peak for the dense case was 4 MiB.

The tight case uses a single product with a 384 KiB worker budget. The
ordinary path placed it on the CPU. The calibrated planner selected
K-axis streaming after observing enough reuse to amortize setup. The
fixed output-axis tiling run on the C ABI took 3.282 ms on average and
uploaded 8.73 MiB per call. Fixed K streaming took 2.496 ms and uploaded
8 MiB per call. Both downloaded 2 MiB.

| API, 2 concurrent queries | Ordinary mean (ms) | Automatic mean (ms) | Ordinary / automatic p95 (ms) | Automatic upload / download (MiB per call) |
| --- | ---: | ---: | ---: | ---: |
| TE C ABI | 3.199 | 2.512 | 3.246 / 2.573 | 7.77 / 1.94 |
| ClickHouse | 4.088 | 3.546 | 4.307 / 3.896 | 7.68 / 1.92 |

The ordinary tight runs recorded zero GPU transfer and zero GPU working
storage. Automatic runs used up to 384 KiB of GPU working storage. The
mean traffic reflects the initial calls that stayed on the CPU before
the setup cost was amortized. The 384 KiB and expression cases were added
for this comparison and use fixed modes in the same benchmark build.

In the scalar expression case the planner kept one fused map. The
fixed CUDA C ABI runs averaged 0.712 ms fused and 0.780 ms separate.
The scalar programs produced no CUDA graph captures. Calibration
requires observed replays before recording a replay alternative.

The tensor-add chain exercised CUDA Graphs with fusion disabled. Two
captures occurred during warmup and 9,216 replays were recorded in the
fixed replay measurement. Its mean was 0.655 ms, compared with 0.659 ms
for separate direct launches and 0.637 ms for the fused path. The fixed
replay run reached 338 MiB process VRAM and 34 MiB of working storage.
The fused path used 274 MiB and 6 MiB respectively. The planner selected
fusion with direct submission on both APIs. Automatic mean latency was
0.648 ms in the C ABI and 1.323 ms in ClickHouse.

[Verification runs](strategies.csv), [fixed calibration runs](strategies-fixed.csv),
and [strategy records](strategies-plans.costs) are available. The strategy
records are an extension to [the operation and transfer table](black.costs).
The comparisons are specific to this GPU, driver, and workload. Dense
and expression differences of a few percent should be read with normal
run-to-run variation. Another process had a CUDA allocation during the
measurements. NVML memory here is attributed to each benchmark process.
