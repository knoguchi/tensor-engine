# Granite Metal operation profiles on M4 Pro

See [dense attention projections](#dense-attention-projections-on-metal) for the latest timings and memory measurements.

These profiles explain the [#189 comparison](../metal-189.md). In the
4,096-token traces, **expert matrix products** account for 6.53 s of the
9.90 s prefill gap against llama.cpp with Flash Attention (FA). For decode,
**attention and routing** together cost TE 43.91 ms/token more than llama.cpp
with FA off. Other operations partly offset that difference.

## Prefill at 4,096 tokens

Milliseconds per prompt, summed across 24 layers. Each column comes from
one instrumented run. GPU rows use the overlap rule below.

| Operation | TE | llama.cpp FA off | llama.cpp FA on |
| --- | ---: | ---: | ---: |
| Expert gate and up | 3761.11 | 493.53 | 454.42 |
| Expert down | 3452.43 | 253.29 | 232.98 |
| Dense Q, K, V and attention output | 1414.89 | 159.00 | 147.41 |
| Attention | 2425.69 | 890.85 | 303.01 |
| KV conversion for FA | 0 | 0 | 31.29 |
| Router and top-k | 22.95 | 4.65 | 4.40 |
| All sampled GPU passes | 11199.35 | 1906.24 | 1266.96 |
| Instrumented step | 11209.37 | 1958.29 | 1310.12 |
| #189 elapsed | 10249.79 | 1992.89 | 1251.05 |

The [TE product kernel](../../../tensor-engine-llm/kernels/granite.metal)
assigns one SIMD group to one scalar result. It reads the activation and Q8
codes for each dot product. Adjacent output columns and tokens have no
explicit tile reuse. The ggml traces show the expert map, zero and
`kernel_mul_mm_id_q8_0_f32` in each expert product. Its
[Metal implementation](https://github.com/ggml-org/ggml/blob/v1.3.0/src/ggml-metal/kernels/mul_mm.metal)
groups routed rows by expert, loads tiles into threadgroup memory and
uses SIMD-group matrix multiply-accumulate. The dense path also uses
matrix tiles. These are the first optimizations to test for prefill.
Both engines launch gate and up separately in these traces.

## Decode at 4,096 tokens

Milliseconds per token averaged across all 16 fixed continuation inputs.

| Operation | TE | llama.cpp FA off | llama.cpp FA on |
| --- | ---: | ---: | ---: |
| Expert gate, up and down | 1.66 | 3.10 | 2.63 |
| Dense projections | 0.66 | 0.91 | 0.81 |
| Attention | 43.39 | 7.29 | 1.35 |
| KV conversion for FA | 0 | 0 | 28.64 |
| Router and top-k | 8.10 | 0.29 | 0.26 |
| All sampled GPU passes | 55.78 | 13.30 | 35.17 |
| Instrumented step | 59.77 | 16.71 | 38.58 |
| #189 elapsed | 55.80 | 15.27 | 37.98 |

- **Attention.** TE assigns one 32-lane group to a query head and scans
  its full prefix serially with online softmax. Decode has just 16 query
  heads per layer. The FA-off trace shows parallel score matrix-vector
  products, softmax and a value product. TE should split the prefix and
  merge partial softmax states on the GPU.
- **Routing.** TE launches one group per token. Each lane computes one
  expert logit with a serial 1,024-element dot product before selecting
  eight experts. ggml uses a parallel Float32 matrix-vector kernel and
  `kernel_topk_moe_f32`. Across all six lengths TE spends 7.88–9.48 ms
  here. At 128 tokens the difference is 7.67 ms of an 8.64 ms step gap.
  Parallelizing the dot products is a better short-context target than
  accelerating the expert products.
- **FA with Float32 KV.** Both reference modes store Float32 KV. In the
  FA-on graph, each step runs 48 `kernel_cpy_f32_f16` conversions on
  permuted cache views before using half-precision attention. At 4,096
  these copies cost 28.64 ms/token while FA saves 5.94 ms/token in attention.
  This explains the reversal in #189 for this KV type. A native half
  cache would be a separate experiment.

| Prompt | TE router | TE attention | FA off attention | FA on attention | FA on KV conversion |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 7.88 | 0.50 | 1.76 | 0.31 | 1.29 |
| 128 | 7.88 | 1.49 | 0.71 | 0.36 | 1.74 |
| 512 | 9.48 | 6.99 | 1.23 | 0.35 | 4.15 |
| 1024 | 8.62 | 12.00 | 1.79 | 0.45 | 7.45 |
| 2048 | 8.34 | 22.36 | 3.93 | 0.96 | 18.74 |
| 4096 | 8.10 | 43.39 | 7.29 | 1.35 | 28.64 |

## Comparing later revisions

[Summary CSV](summary.csv) contains all 36 phase measurements in ms per
prompt or token. The 18 compressed CSVs under `m4-pro/` retain start/end
ticks, clock calibration, step duration, operation and node. For ggml
they also list the pipeline functions within each encoded group. Step 0
is prefill. Steps 1–16 are decode. All 306 predictions matched their own
#189 controls, including the differences between engines.

The instrumented copies attach Metal timestamp counters to each TE dispatch
and each ggml operation group, retaining ggml fusion. GPU clocks are calibrated
per step against uptime in nanoseconds. The analyzer divides overlapping
intervals equally among active passes so the total is their union. Empty
ggml nodes without dispatches are skipped. The `outside` column is elapsed
time outside sampled passes, including submission gaps and synchronization.
The TE interval runs from command setup to completion, and the reference
includes batch assembly and CPU argmax. Both exclude trace resolution and
file writes. Additional encoder boundaries can change concurrency and CPU
costs. The differences from #189 also include run-to-run variation. Use
#189 for throughput, especially for short prompts where the 32-token
prefill ranking changed. The traces identify expensive operations but
cannot isolate the gain from individual algorithm changes.

## Reproduce

Run from the repository root on Apple silicon with Python 3.11+, Rust,
CMake, clang, uv and Homebrew llama.cpp 1.2.0 with ggml 1.3.0. The run
used macOS 27.0.1 and the TE implementation from #189. Set MODEL to the
same Granite GGUF as #189. The build script downloads the pinned ggml
source, checks its hash and instruments disposable source copies. Use
a new directory for each revision. The recorder resumes an interrupted
run by skipping existing archives.

```sh
tools=benchmarks/granite/metal-profile
bash "$tools/build.sh" target/profile
uv run --with gguf tensor-engine-llm/examples/granite/export.py "$MODEL" target/profile/model --q8
python3 "$tools/record.py" target/profile "$MODEL" target/profile/traces
python3 "$tools/analyze.py" target/profile/traces > target/profile/summary.csv
```

Replay the saved profiles without a GPU or model with
`python3 benchmarks/granite/metal-profile/analyze.py benchmarks/granite/metal-profile/m4-pro`.

## Grouped Q8_0 expert products

The [Metal implementation](../../../tensor-engine-llm/kernels/granite.metal)
now groups the selected routes once per layer whenever the batch has more
than one input row. A GPU histogram and prefix sums give each expert a
contiguous list of route indices. Gate, up and down reuse that list.
Four SIMD groups accumulate a 32 × 32 output tile in Float32. For every
32 values along K they share 8 KiB of threadgroup storage for activations
and decoded Q8_0 weights. The final scatter reuses the activation panel and
restores the original top-k slot order. Single-row decode keeps the previous
dot-product kernel.

### Comparison with the saved controls

All pairs below show [#189](../metal-189.csv) followed by the
[grouped run](grouped-times.csv) on M4 Pro. Times exclude model setup.
Each first trial uses a fresh process and the same 16 fixed decode inputs.
All 102 predictions matched #189. Input and output byte counts were unchanged.

| Prompt | Prefill tok/s | Speedup | Decode tok/s | Peak process MiB |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 361.67 → 463.13 | 1.28× | 77.36 → 78.32 | 1452.70 → 1452.78 |
| 128 | 587.81 → 1542.56 | 2.62× | 67.88 → 69.59 | 1470.80 → 1470.77 |
| 512 | 478.44 → 1886.41 | 3.94× | 51.32 → 45.55 | 1542.86 → 1542.91 |
| 1024 | 333.96 → 1230.21 | 3.68× | 36.35 → 38.76 | 1653.70 → 1639.03 |
| 2048 | 455.04 → 1142.22 | 2.51× | 28.29 → 28.35 | 1846.13 → 1831.05 |
| 4096 | 399.62 → 842.92 | 2.11× | 17.92 → 17.62 | 2249.33 → 2219.22 |

The first 512-token decode was 11.26% slower. Four additional grouped
trials gave 56.89, 56.70, 54.46 and 51.78 tok/s. The five-run median was
54.46 tok/s. The single saved control cannot establish a steady-state
decode improvement or regression. The measured macOS process footprint
varied across runs. The additional persistent Metal buffers cost 147,952
bytes at 4,096 tokens, including the route permutation and tile descriptors.

### Expert GPU time

The [original profile](summary.csv) was published as GitHub PR #191.
The [new profile](grouped.csv) uses the same overlap accounting. Times
are milliseconds per prompt across all 24 layers. New totals include the
cost of grouping. The baseline column in both CSVs refers to the ordinary
#189 call times.

| Prompt | Original products | Build tiles | New gate + up | New down | New total | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 47.41 | 0.12 | 15.97 | 7.31 | 23.40 | 2.03× |
| 128 | 174.32 | 0.16 | 18.25 | 9.23 | 27.64 | 6.31× |
| 512 | 600.57 | 0.54 | 46.51 | 23.29 | 70.34 | 8.54× |
| 1024 | 1687.15 | 0.75 | 81.94 | 40.75 | 123.44 | 13.67× |
| 2048 | 3487.88 | 2.04 | 252.01 | 126.66 | 380.71 | 9.16× |
| 4096 | 7213.53 | 4.37 | 576.39 | 290.83 | 871.59 | 8.28× |

At 4,096 tokens attention now accounts for 2,454 ms and dense projections
for 1,424 ms of the 4,891 ms sampled GPU time. Expert products plus grouping
account for 17.8%, down from 64.4%. The new trace contains 388 prefill
passes and 364 per single-token decode. Each prefill layer adds one pass.

To reproduce #193, check out `08d7495` and use the build and packed export above.
Record to a new directory. The TE-only mode reuses the saved llama.cpp results.

```sh
tools=benchmarks/granite/metal-profile
python3 "$tools/grouped_run.py" target/profile/model target/timings > timings.csv
python3 "$tools/record.py" target/profile "$MODEL" target/profile/grouped --te-only
python3 "$tools/analyze.py" target/profile/grouped --te-only > grouped.csv
```

## Paged Flash Attention and projection reuse

On the M4 Pro the new path beats both saved llama.cpp decode rates at
five of six lengths. At 128 tokens llama.cpp with FA off remains faster.
Prefill comes within 2% of the faster llama.cpp result at 1,024 tokens.
At 4,096 tokens the back-to-back sweep still trails llama.cpp FA by 21.5%.

For a single request, one SIMD group reads eight queries and advances by
one 16-token KV page at a time. It updates the maximum, denominator and
weighted values in Float32 without a global score matrix. A partial last
page masks recycled values. Mixed requests keep independent scans. For
one new token, up to 64 groups per head scan disjoint prefix ranges and
merge at a common softmax maximum.

The speed changes also include parallel router logits, 32 × 64 tiles for
dense and routed projections, and an in-place SiLU and multiply in the up
projection. This removes one full routed activation buffer during prefill.
The shader unrolls the fixed-size fragment loops to avoid dynamic indexing.
Only the KV page count varies inside the attention scan.

### End-to-end results

Prefill / decode in tokens per second. Each new cell uses the medians of
[three fresh processes](flash-times.csv) per length, run in ascending order
for three sweeps. [#193](grouped-times.csv) has one sample per length and
five at 512, where we use the median. Both llama.cpp columns reuse the
[single runs from #189](../metal-189.md). These are cold calls without
warm-up. Short calls include first-use costs. The runs were recorded at
different times and small differences may reflect system conditions.

| Prompt | TE #193 | TE new | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 463.1 / 78.3 | 793.5 / 196.7 | 238.0 / 126.6 | 205.2 / 121.9 |
| 128 | 1542.6 / 69.6 | 2260.2 / 198.0 | 2792.8 / 208.7 | 2407.6 / 176.6 |
| 512 | 2030.6 / 54.5 | 4368.6 / 189.3 | 4909.0 / 109.1 | 5004.2 / 112.4 |
| 1024 | 1230.2 / 38.8 | 4726.5 / 167.8 | 4813.0 / 146.5 | 4615.6 / 63.7 |
| 2048 | 1142.2 / 28.3 | 3010.2 / 120.5 | 3089.6 / 83.2 | 4568.3 / 33.2 |
| 4096 | 842.9 / 17.6 | 2569.0 / 113.9 | 2055.3 / 65.5 | 3274.0 / 26.3 |

All three sweeps matched 102/102 CPU greedy predictions each, as did
#193. The saved llama.cpp predictions match 98/102 with FA off and
101/102 with FA on. Each prompt contributes one prediction plus 16
teacher-forced steps. The Metal unit test separately checks every output
element against a serial scan at absolute tolerance 0.0001, including
reversed physical pages, non-aligned prefixes and uneven partitions.

### Prompt plus 16 decode steps

The following totals in milliseconds combine the two measured phases.
Compute `1000 × (prompt / prefill_rate + 16 / decode_rate)` per trial,
then take the median. Each llama.cpp column keeps one FA setting for the
whole request. The new TE total is below both saved totals in five cases.
The 128-token prompt is the exception.

| Prompt | TE #193 | TE new | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 273 | 123 | 261 | 287 |
| 128 | 313 | 139 | 123 | 144 |
| 512 | 546 | 202 | 251 | 245 |
| 1024 | 1245 | 312 | 322 | 473 |
| 2048 | 2357 | 813 | 855 | 931 |
| 4096 | 5768 | 1730 | 2237 | 1859 |

### Memory

Median peak process footprint / allocated Metal buffers in MiB.
The process measurement can omit llama.cpp's 1,354.69 MiB file-backed
weights. Compare the second numbers for buffer capacity.

| Prompt | TE #193 | TE new | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1453 / 1362 | 1460 / 1362 | 203 / 1385 | 189 / 1385 |
| 128 | 1471 / 1380 | 1477 / 1378 | 191 / 1405 | 190 / 1405 |
| 512 | 1543 / 1452 | 1543 / 1445 | 248 / 1534 | 242 / 1531 |
| 1024 | 1639 / 1549 | 1631 / 1533 | 307 / 1692 | 296 / 1685 |
| 2048 | 1831 / 1741 | 1808 / 1709 | 446 / 2013 | 414 / 1996 |
| 4096 | 2219 / 2125 | 2160 / 2061 | 771 / 2999 | 671 / 2629 |

### GPU timestamps

Milliseconds across all layers at 4,096 tokens. Decode is per token.
[New traces](flash.csv) and [#193](grouped.csv) use the same pass
accounting as [the original traces](summary.csv). The baseline column
in each CSV refers to #189. Profiled passes have instrumentation overhead.

| Operation | TE #193 | TE new | llama.cpp FA off | llama.cpp FA on |
| --- | ---: | ---: | ---: | ---: |
| Prefill attention | 2454.37 | 393.92 | 890.85 | 303.01 |
| Prefill KV conversion | 0 | 0 | 0 | 31.29 |
| Dense projections | 1424.33 | 207.86 | 159.00 | 147.41 |
| Gate, up, GLU and down | 920.67 | 881.78 | 775.37 | 713.93 |
| All prefill GPU passes | 4890.94 | 1568.91 | 1906.24 | 1266.96 |
| Decode attention including merge | 43.65 | 2.47 | 7.29 | 1.35 |
| Decode KV conversion | 0 | 0 | 0 | 28.64 |
| Decode routing | 8.14 | 0.43 | 0.29 | 0.26 |
| All decode GPU passes | 56.35 | 7.88 | 13.30 | 35.17 |

Prefill attention became 6.23× faster at 4,096 tokens. At 32 tokens its
cost increased from 0.46 to 0.53 ms. The largest remaining prefill gap
against llama.cpp FA is in the expert projections and GLU, about 168 ms
of the 302 ms GPU gap at 4,096. The TE tile builder adds 4.53 ms.

### Sensitivity to run spacing

A [separate check](flash-rested.csv) paused 15 seconds before each of
three fresh processes per long prompt. Median prefill / decode reached
3,268 / 108 at 2,048 and 2,693 / 116 at 4,096. The prefill gap to the
saved FA-on run persisted. We did not measure GPU clocks or temperature.

Use the packed model and instrumented build described above. Run timings
from an uninstrumented checkout and use fresh output directories.

```sh
tools=benchmarks/granite/metal-profile
python3 "$tools/grouped_run.py" target/profile/model target/sweep --trials 3 > flash-times.csv
python3 "$tools/grouped_run.py" target/profile/model target/rest --trials 3 --rested-long > flash-rested.csv
python3 "$tools/record.py" target/profile "$MODEL" target/profile/flash --te-only
python3 "$tools/analyze.py" target/profile/flash --te-only > flash.csv
python3 "$tools/test_analysis.py"
```

## Fused expert projections on Metal

### Changes since #194

- Four SIMD groups now compute a 64 × 64 tile. Each group accumulates
  sixteen 8 × 8 fragments. The shared panels store each fragment contiguously.
  A group without live output rows still stages its panel and joins the
  barriers. It skips the matrix products.
- One dispatch loads a normalized row for both gate and up, dequantizes
  the Q8_0 codes and applies SiLU and multiplication in registers. Inputs,
  products and accumulators remain Float32. The intermediate stays in
  expert order until the down projection scatters it into route order.
- This eliminates one write and one read of the raw gate tensor. For
  4,096 rows, eight selected experts and 512 hidden values, that saves
  128 MiB of logical traffic per full layer. Physical DRAM traffic depends
  on caching. The same buffer still holds the GLU result.
- Once the last layer has written every KV entry and completed attention,
  only one FFN row per request contributes to greedy selection. Gather
  those rows, run the FFN and add the residuals at their original positions.
  A single remaining row uses the existing decode kernels. The prefill pass
  count drops from 364 to 341 for one request.
- Within each KV page, each head's 16 keys and 16 values are adjacent.
  The attention kernel still evaluates eight queries per SIMD group.

### Measurements

The [new sweep](expert-times.csv) and [#194](flash-times.csv) each use
three fresh processes per length on M4 Pro. We report medians across the
three sweeps. The [llama.cpp controls](../metal-189.csv) are the saved
single runs from #189. All columns use the same prompt and 16 fixed
continuation inputs. Process startup and model loading are excluded.
The 102 greedy predictions in each new sweep matched the CPU reference.
The saved llama.cpp results matched 98 without FA and 101 with FA.

Prefill / decode in tokens per second. The last column compares prefill
to #194.

| Prompt | TE #194 | TE fused | llama.cpp FA off | llama.cpp FA on | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 793.5 / 196.7 | 781.9 / 188.9 | 238.0 / 126.6 | 205.2 / 121.9 | -1.5% |
| 128 | 2260.2 / 198.0 | 1919.4 / 189.3 | 2792.8 / 208.7 | 2407.6 / 176.6 | -15.1% |
| 512 | 4368.6 / 189.3 | 4289.8 / 188.5 | 4909.0 / 109.1 | 5004.2 / 112.4 | -1.8% |
| 1024 | 4726.5 / 167.8 | 5434.8 / 176.4 | 4813.0 / 146.5 | 4615.6 / 63.7 | +15.0% |
| 2048 | 3010.2 / 120.5 | 5180.2 / 135.0 | 3089.6 / 83.2 | 4568.3 / 33.2 | +72.1% |
| 4096 | 2569.0 / 113.9 | 3081.2 / 117.1 | 2055.3 / 65.5 | 3274.0 / 26.3 | +19.9% |

At 1,024 and 2,048 tokens the median prefill rates exceed the faster
llama.cpp configuration by 12.9% and 13.4%. At 4,096 the new rate is
5.9% below FA on. At 128 the median fell 15.1% from #194, even though
the sampled GPU passes fell from 56.53 to 47.20 ms. The cold measurements
include first-use costs. One profile cannot identify the cause.

Median peak process footprint / Metal buffers in MiB, then total time in
ms for the prompt and 16 decode steps. Totals use the per-trial formula
above. Metal buffer capacity changes by at most 8 KiB because there are
fewer tile descriptors.

| Prompt | #194 MiB | Fused MiB | #194 ms | Fused ms | FA off ms | FA on ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1460 / 1362 | 1460 / 1362 | 123 | 128 | 261 | 287 |
| 128 | 1477 / 1378 | 1477 / 1378 | 139 | 148 | 123 | 144 |
| 512 | 1543 / 1445 | 1543 / 1445 | 202 | 205 | 251 | 245 |
| 1024 | 1631 / 1533 | 1631 / 1533 | 312 | 279 | 322 | 473 |
| 2048 | 1808 / 1709 | 1808 / 1709 | 813 | 514 | 855 | 931 |
| 4096 | 2160 / 2061 | 2160 / 2061 | 1730 | 1466 | 2237 | 1859 |

### GPU comparison

Prefill milliseconds summed across 24 layers. The expert total includes
gate, up, GLU and down. For TE it excludes building the routing permutation.
For llama.cpp the expert mapping passes are part of the products. The
[new profile](expert.csv) groups the fused dispatch under `gate_up`.
The small separate GLU pass belongs to the last layer. The `baseline`
column still points to #189.

| Tokens | Engine | Gate + up | Separate GLU | Down | Expert total | Dense | Attention | All GPU passes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | TE #194 | 159.16 | 0.0 | 79.55 | 238.71 | 57.29 | 54.28 | 374.88 |
| 2048 | TE fused | 193.87 | 0.01 | 95.7 | 289.58 | 73.98 | 64.32 | 458.03 |
| 2048 | llama.cpp FA on | 236.07 | 11.48 | 124.42 | 371.97 | 81.35 | 81.02 | 582.81 |
| 4096 | TE #194 | 580.88 | 0.0 | 300.9 | 881.78 | 207.86 | 393.92 | 1568.91 |
| 4096 | TE fused | 470.2 | 0.01 | 227.25 | 697.45 | 181.13 | 304.2 | 1256.15 |
| 4096 | llama.cpp FA on | 454.42 | 26.54 | 232.98 | 713.93 | 147.41 | 303.01 | 1266.96 |

At 4,096 tokens, expert time fell 20.9% versus #194 and was 2.3% below
llama.cpp FA on. Total sampled GPU time was 0.9% lower than llama.cpp.
These are single instrumented runs, separate from the throughput sweep.
At 2,048 the expert sample took 21.3% longer than #194 even as the
uninstrumented median improved. The two measurements show substantial
variation. They cannot attribute the full speedup to fusion alone.

### Long prompts with a pause between runs

We repeated the same [15-second spacing check](expert-rested.csv) as
[#194](flash-rested.csv) with three processes per length. The new median
prefill / decode rates were 4,070 / 91.4 at 2,048 and 2,997 / 116.4 at
4,096. The previous medians were 3,268 / 107.9 and 2,693 / 115.8.
Both prefill medians improved over #194. Neither exceeded the saved
llama.cpp FA-on rate in this check. The decode median at 2,048 fell
15.3% despite the unchanged single-token expert kernels. We have no
clock or thermal measurements that explain the difference.

### Validation and reproduction

The Metal tests compare every fused output to an independent Float32
calculation with distinct gate and up weights. They check exact down
products, nonuniform routes, empty experts and 63, 64 and 65 row
boundaries. The model tests cover reordered mixed requests, cancellation
and page reuse.

Use the instrumented build and packed export described above. Run timing
commands from the regular checkout. The final command replays the archived
profiles and verifies the predictions and actual dispatch counts.

```sh
tools=benchmarks/granite/metal-profile
python3 "$tools/grouped_run.py" target/profile/model target/expert-sweep --trials 3 > expert-times.csv
python3 "$tools/record.py" target/profile "$MODEL" target/profile/expert --te-only
python3 "$tools/analyze.py" target/profile/expert --te-only > expert.csv
python3 "$tools/grouped_run.py" target/profile/model target/expert-rest --trials 3 --rested-long > expert-rested.csv
python3 "$tools/test_analysis.py"
```

## Dense attention projections on Metal

### ARM64 correctness

The default CPU build and the optional Metal path are tested independently.
The M4 Pro ran the workspace release tests natively on
`aarch64-apple-darwin`. The M4 Pro reported Neon for floating-point products and Portable and NeonDot for byte products. The CPU tests check the portable and available SIMD
implementations against exact arithmetic and check that packed weights and
different row counts preserve results. The Linux ARM64 job also passed on
the [#195 baseline](https://github.com/knoguchi/tensor-engine/pull/195).

The new Metal test computes all Q, K, V and residual elements independently
on the CPU using exactly representable input values and two Q8 scales.
It checks the rotation and the placement in reversed physical pages,
including untouched storage before a prefix and in another layer. Cases
include 2, 7, 8, 63, 64 and 65 rows, plus a last-query-only projection.
The absolute error limit is 0.0001. The model tests cover mixed requests,
cancellation and page reuse.

```sh
cargo test --release --workspace --locked
cargo test --release --locked -p tensor-engine-cpu --lib --tests -- --nocapture
cargo test --release --locked -p tensor-engine-llm --features metal
GRANITE_Q8=target/profile/model cargo test --release --locked -p tensor-engine-llm --features metal --test metal_granite -- --include-ignored
```

### What changed

Each prefill layer now launches Q, K and V in one grid. Each block
projects a single head for up to 64 rows. The epilogue rotates Q and K
and writes K and V directly into the paged cache. The output projection
adds the scaled residual in place. This removes four dispatches per layer,
reducing a single prompt from 341 to 245 passes. Decode retains the
single-row path and needs just one row of K and V scratch.

The final layer of a single request computes Q, attention and the output
projection only for the last row. Every row still contributes K and V.
Mixed requests keep all query rows so that requests with different
prefixes and page tables remain independent. Q8 weights stay packed and
both inputs and accumulators use Float32.

### M4 Pro results

[New measurements](dense-times.csv) and [#195](expert-times.csv) use
the medians of three sweeps with a fresh process per prompt. Both
llama.cpp columns reuse the [single runs from #189](../metal-189.csv).
Each cell gives prefill / decode tokens per second. The change column
compares prefill with #195. Each new sweep matched 102/102 saved CPU
predictions across six prompts and 16 teacher-forced decode steps per
prompt.

| Prompt | TE #195 | TE dense | llama.cpp FA off | llama.cpp FA on | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 781.9 / 188.9 | 813.0 / 197.8 | 238.0 / 126.6 | 205.2 / 121.9 | +4.0% |
| 128 | 1919.4 / 189.3 | 2161.6 / 194.9 | 2792.8 / 208.7 | 2407.6 / 176.6 | +12.6% |
| 512 | 4289.8 / 188.5 | 4335.6 / 187.0 | 4909.0 / 109.1 | 5004.2 / 112.4 | +1.1% |
| 1024 | 5434.8 / 176.4 | 5464.0 / 175.9 | 4813.0 / 146.5 | 4615.6 / 63.7 | +0.5% |
| 2048 | 5180.2 / 135.0 | 5397.9 / 152.1 | 3089.6 / 83.2 | 4568.3 / 33.2 | +4.2% |
| 4096 | 3081.2 / 117.1 | 3100.2 / 121.1 | 2055.3 / 65.5 | 3274.0 / 26.3 | +0.6% |

At 4,096 tokens prefill ranged from 2,995 to 3,274 tok/s. The median
remained 5.3% below llama.cpp FA on. The best trial was effectively tied.
The median gain over #195 is small relative to the run-to-run variation.

Peak process footprint / allocated Metal buffers in MiB, followed by total
time in ms for prefill and 16 decode steps. As above, compute totals from
the paired rates in each trial before taking the median.

| Prompt | #195 MiB | Dense MiB | #195 ms | Dense ms | FA off ms | FA on ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1460 / 1362 | 1461 / 1362 | 128 | 131 | 261 | 287 |
| 128 | 1477 / 1378 | 1477 / 1378 | 148 | 142 | 123 | 144 |
| 512 | 1543 / 1445 | 1541 / 1443 | 205 | 202 | 251 | 245 |
| 1024 | 1631 / 1533 | 1628 / 1529 | 279 | 278 | 322 | 473 |
| 2048 | 1808 / 1709 | 1800 / 1701 | 514 | 485 | 855 | 931 |
| 4096 | 2160 / 2061 | 2144 / 2045 | 1466 | 1454 | 2237 | 1859 |

### GPU timestamps

Milliseconds per prompt from [#195](expert.csv), [the fused version](dense.csv)
and [llama.cpp](summary.csv). In the new profile, Dense includes rotation,
KV stores and the attention residual. The remaining residual pass applies
expert outputs. Compare the sum of these categories across versions.
The sum includes the expert residual for every engine. Each row comes
from one instrumented run. The baseline field in the CSV refers to #189.

| Tokens | Engine | Dense | RoPE and store | Residual | Sum | Attention | GPU total | Passes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | TE #195 | 73.98 | 4.3 | 15.42 | 93.71 | 64.32 | 458.03 | 341.0 |
| 2048 | TE dense | 60.33 | 0.0 | 8.51 | 68.84 | 50.11 | 367.13 | 245.0 |
| 2048 | llama.cpp FA on | 81.35 | 10.73 | 14.76 | 106.84 | 81.02 | 582.81 | 582.0 |
| 4096 | TE #195 | 181.13 | 11.72 | 38.46 | 231.3 | 304.2 | 1256.15 | 341.0 |
| 4096 | TE dense | 183.57 | 0.0 | 26.09 | 209.65 | 303.6 | 1263.85 | 245.0 |
| 4096 | llama.cpp FA on | 147.41 | 19.47 | 40.18 | 207.06 | 303.01 | 1266.96 | 582.0 |

The combined time fell 26.5% at 2,048 and 9.4% at 4,096. The full GPU
sample at 4,096 rose 0.6% from #195, so the lower projection cost did
not yield a clear end-to-end win at that length.

### Spaced runs and reproduction

The [15-second spacing check](dense-rested.csv) also matched the CPU
predictions. At 2,048 tokens the median prefill / decode rates were
4,082 / 91.8 tok/s versus [4,070 / 91.4 in #195](expert-rested.csv).
At 4,096 they were 2,990 / 120.0 versus 2,997 / 116.4. The two
schedules give different results. Neither establishes a sustained
4,096-token prefill advantage over the saved llama.cpp FA-on run.

Use the packed model and profiling build above. Use fresh output
directories and run ordinary timings from the uninstrumented checkout.

```sh
tools=benchmarks/granite/metal-profile
python3 "$tools/grouped_run.py" target/profile/model target/dense-sweep --trials 3 > dense-times.csv
python3 "$tools/record.py" target/profile "$MODEL" target/profile/dense --te-only
python3 "$tools/analyze.py" target/profile/dense --te-only > dense.csv
python3 "$tools/grouped_run.py" target/profile/model target/dense-rest --trials 3 --rested-long > dense-rested.csv
python3 "$tools/test_analysis.py"
```
