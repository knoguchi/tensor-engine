# Granite Metal operation profiles on M4 Pro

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

To reproduce from a clean checkout, use the build and packed export above.
Record to a new directory. The TE-only mode reuses the saved llama.cpp results.

```sh
tools=benchmarks/granite/metal-profile
python3 "$tools/grouped_run.py" target/profile/model target/timings > timings.csv
python3 "$tools/record.py" target/profile "$MODEL" target/profile/grouped --te-only
python3 "$tools/analyze.py" target/profile/grouped --te-only > grouped.csv
```
