# Comparing Granite with llama.cpp

Run the Tensor Engine Granite example and libllama on one sequence with the
same prompt and continuation. This measures the cost of evaluating the graph,
updating the KV cache and choosing the most likely next token. It excludes
tokenization, model loading, weight conversion, graph construction and output
printing. Tensor Engine resolves shapes and constructs its execution plan on
each step, as in the example.

See the [M4 Pro comparison](metal-189.md) for TE CPU, TE Metal and llama.cpp
Metal with Flash Attention enabled and disabled.

## Pull request numbers

The tables and `granite-prN` paths use [GitHub pull request numbers](https://github.com/knoguchi/tensor-engine/pulls?q=is%3Apr).
Historical commit messages and raw archives on black retain the original
plan numbers. Use this mapping to locate those artifacts.

| Original plan | GitHub |
| --- | --- |
| 0–3 | #14–#17 |
| 4 | #19 |
| 5–16 | #21–#32 |
| 17–19 | #36–#38 |
| 20–33 | #44–#57 |

## Run the CPU benchmark

Use a trusted, single-file **Granite 3.1 1B A400M Instruct Q8_0** GGUF with
tied embeddings. The reference loader accepts F32 and Q8_0 tensors. Allow
at least 12 GiB of free RAM for the in-memory F32 conversion. No expanded
model is written to disk.

The tested toolchain includes Python 3.13 with gguf 0.19.0 and NumPy 2.5.5,
Rust, a C++17 compiler, pkg-config and Homebrew libllama 1.2.0 with ggml 1.3.0.
The C++ driver uses the extended batch API and POSIX fmemopen. Other versions
of libllama may have different APIs. From the repository root run

```sh
python3 benchmarks/granite/run.py /path/to/granite-3.1-1b-a400m-instruct-Q8_0.gguf \
    --prompt 128 --decode 128 --repeats 5 --output baseline.json
```

Use a fresh output path for every run. The JSON includes the input IDs,
model hash, toolchain, per-step nanoseconds, predictions and summary statistics.
Run the summary tests without a model using
`python3 -B -m unittest discover -s benchmarks/granite`.

## Interpret the results

- The CPU benchmark uses one CPU thread, F32 KV and no GPU offload. Flash attention is disabled
  in libllama. The two F32 paths expand the **same** quantized weights before
  timing. The native path keeps llama.cpp's Q8_0 weights and is reported separately.
- The fixture contains the first 640 token IDs from the repository README at
  9a6b403, tokenized with the model and `llama-tokenize --ids`. Supply a longer
  whitespace-separated ID file with `--tokens` for longer contexts.
- Each pass starts from an empty cache. Discard one full warmup. The first
  call processes the entire prompt and predicts one token. Subsequent calls
  process one fixed input token each, even when predictions differ. Position
  zero in the mismatch list is the prediction after the prompt.
- Report the median of per-pass throughputs. Decode throughput divides the
  number of single-token calls by their total time. Latency percentiles pool
  the measured decode steps. The ratio divides Tensor Engine throughput by
  llama.cpp F32 throughput. A value above one favors Tensor Engine.
- Matching top-1 IDs do not establish equality of all logits. This is a
  fixed-input workload with one thread, so it cannot predict the throughput
  of unconstrained generation or a multithreaded server.

## Baseline on Apple M4 Pro

Measured at `d772368` on top of `develop` at `9a6b403`, with 48 GiB unified
memory, macOS 27.0.1, rustc 1.100.0, Apple clang 21.0.0 and the library
versions above. Use the command above and repeat with `--prompt 512` and
a different report path. Each row covers five passes of 128 decode steps
after one warmup. Model SHA-256
`087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8`.

| Input tokens | CPU implementation | Prefill tok/s | Decode tok/s | First token ms | Decode p50 ms | Decode p95 ms | Top-1 matches with engine |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | Tensor Engine F32 | 33.25 | 16.19 | 3,850 | 61.64 | 62.67 | — |
| 128 | llama.cpp F32 | 27.02 | 25.96 | 4,737 | 38.16 | 41.31 | 129/129 |
| 128 | llama.cpp Q8_0 | 186.20 | 100.75 | 687 | 9.79 | 10.59 | 127/129 |
| 512 | Tensor Engine F32 | 33.42 | 14.68 | 15,319 | 67.70 | 72.05 | — |
| 512 | llama.cpp F32 | 25.87 | 23.88 | 19,788 | 41.87 | 42.86 | 129/129 |
| 512 | llama.cpp Q8_0 | 131.23 | 74.38 | 3,901 | 13.45 | 13.63 | 126/129 |

At matched F32 precision, Tensor Engine reached 1.23× and 1.29× llama.cpp
prefill throughput, and 0.62× and 0.61× its decode throughput. Across the five
passes, F32 decode rates ranged from 16.17 to 16.25 vs 25.90 to 26.04 tok/s
at 128 input tokens and 14.59 to 14.87 vs 23.64 to 23.98 tok/s at 512.

Two experiments can separate costs that the overall numbers cannot identify.

1. Keep the weights quantized in the engine and check predictions again.
   The native llama.cpp run changed top-1 at positions 11 and 107 for the
   shorter input and 13, 25 and 30 for the longer one.
2. Compare the original full-cache output with [incremental updates](#granite-fusion-and-kv-updates).
   The original example returned 2 × 24 layers × 8 KV heads × 64 elements × 4 bytes
   per cached token. Over 128 decode calls that totals 2,310 MiB of logical
   cache output at prompt length 128 and 6,918 MiB at 512. These are
   calculated output sizes. Profiling is needed to establish memory traffic
   and the fraction of latency spent on copies.

## CUDA budget sweep

Use Linux with nvcc and an NVIDIA GPU. Install the Python dependencies
above and build llama.cpp with CUDA. Pass the CMake build directory
containing `CMakeCache.txt` and shared libraries in `bin/`. The driver
uses the corresponding source headers and checks that llama.cpp reports
full layer offload. Set `MODEL` to the same GGUF used for the CPU run.

```bash
export LD_LIBRARY_PATH="$BUILD/bin:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
python3 benchmarks/granite/run.py "$MODEL" --llama-build "$BUILD" \
    --cuda-mib 64 256 512 1024 --prompt 128 --decode 128 --repeats 5 \
    --output granite-cuda.json
```

The runner loads the expanded weights once for Tensor Engine. It times
CPU execution first, then a fresh [device session](../../tensor-engine-llm/README.md#run-with-a-device-budget)
for each budget in order. Each pass resets the KV cache. Device weights
survive the reset, so measured prompt ingestion starts after one complete
warmup. The report records logical weight bytes retained after every step. The
budget includes workspace and intermediate tensors. It excludes driver
allocations and host memory.

The two llama.cpp runs request full CUDA offload, including attention and
the KV cache. The memory budgets apply only to Tensor Engine. Both drivers
use one host compute thread, fixed token IDs and greedy top-1 selection.
llama.cpp uses F32 KV with flash attention disabled. Its F32 run expands
the same Q8_0 weights as Tensor Engine. Its native run keeps the GGUF
weights quantized. These settings compare the same input workload and
do not tune llama.cpp for peak throughput.

Use `python3 benchmarks/performance/compare.py old.json new.json` to compare
matching runs. The `engine` series is the Tensor Engine CPU baseline,
`gpu-...MiB` identifies a mixed session, and `f32` and `native` identify
llama.cpp. Top-1 disagreements use the CPU baseline as the reference.

### RTX 4070 Ti SUPER results

The [raw report](../performance/history/0.3.0-dev-granite-cuda.json.gz)
uses Tensor Engine `4c1d4ab`, llama.cpp `d3178706c` with CUDA 13,
driver 595.112.07 and an Intel Core i7-14700KF on Linux. Both llama.cpp
runs offloaded 25/25 layers. The GGUF hash matches the Apple baseline.
Each row is the median throughput of five passes after a warmup, with
128 prompt tokens and 128 fixed continuation tokens. The p95 pools 640
decode steps. Retained MiB is the logical weight cache after the last
decode step. It excludes activations, driver memory and KV storage.

| Implementation | Budget MiB | Retained MiB | Prefill tok/s | Decode tok/s | Decode p95 ms | Top-1 matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tensor Engine CPU F32 | — | — | 36.15 | 17.22 | 59.62 | — |
| Tensor Engine mixed F32 | 64 | 62.80 | 37.02 | 11.93 | 85.73 | 129/129 |
| Tensor Engine mixed F32 | 256 | 254.80 | 37.33 | 10.43 | 97.70 | 129/129 |
| Tensor Engine mixed F32 | 512 | 483.20 | 37.31 | 16.73 | 61.16 | 129/129 |
| Tensor Engine mixed F32 | 1024 | 483.20 | 38.00 | 16.80 | 60.81 | 129/129 |
| llama.cpp CUDA F32 | — | — | 9222.12 | 281.05 | 3.56 | 129/129 |
| llama.cpp CUDA Q8_0 | — | — | 18368.21 | 614.21 | 1.62 | 127/129 |

For Tensor Engine, 1,024 MiB gave the highest observed prefill rate,
about 5% above the CPU. The CPU led decode. Both 512 and 1,024 MiB
retained the same 483.20 MiB throughout the measured passes. Prefill
times overlap across budgets, and the conditions ran in a fixed order.
Do not infer an optimal budget from the small difference between them.

At matched F32 weight storage, llama.cpp CUDA processed about 243 times
as many prompt tokens and 16.7 times as many decode tokens per second as
the 1,024 MiB session. Native Q8_0 changed top-1 at positions 11 and 110.
The next inputs were fixed, so those differences did not change the workload.

## Selected expert products

Granite selects eight of 32 experts per token in each of 24 layers.
At `8f31280`, the CPU performed all three expert products per layer.
At `fd8f92a`, a CUDA kernel reads the chosen matrices directly using
their indices. It avoids constructing a separate tensor of selected
weights. Each projection still needs a 64 MiB bank of 32 F32 matrices
on the device. All 72 banks together occupy 4,608 MiB.

Use the CUDA environment above. Omit `--profile profile.csv` on the
earlier revision and save its report as `before.json`.

```sh
python3 benchmarks/granite/run.py "$MODEL" --llama-build "$BUILD" \
    --cuda-mib 6144 --prompt 128 --decode 128 --repeats 5 \
    --profile profile.csv --output after.json
python3 benchmarks/granite/ops.py profile.csv
python3 benchmarks/performance/compare.py before.json after.json
```

We ran [before](../performance/history/granite-before-selected.json.gz)
and [after](../performance/history/granite-after-selected.json.gz) on the
same RTX 4070 Ti SUPER and i7-14700KF with one CPU thread, F32 KV and
the same fixed tokens. Each run used one warmup and five timed passes.
Both llama.cpp CUDA cases used `d3178706c` with 25/25 layers offloaded.
Only Tensor Engine had a 6 GiB device budget. CPU and llama.cpp rows
below come from the second run.

| Implementation | Prefill tok/s | Decode tok/s | Decode p95 ms | Top-1 matches vs CPU |
| --- | ---: | ---: | ---: | ---: |
| Tensor Engine CPU F32 | 36.24 | 17.28 | 59.23 | reference |
| Tensor Engine mixed F32 before | 37.91 | 16.88 | 60.94 | 129/129 |
| Tensor Engine mixed F32 after | 702.44 | 41.89 | 25.34 | 129/129 |
| llama.cpp CUDA F32 | 9197.36 | 281.20 | 3.56 | 129/129 |
| llama.cpp CUDA Q8_0 | 18444.62 | 617.04 | 1.62 | 127/129 |

Retained weights grew from 483.20 to 5,091.20 MiB. Prefill throughput
rose 18.53× and decode rose 2.48×. At matched F32 storage llama.cpp
still ran 13.1× faster for prefill and 6.7× faster for decode.

### Operation times

The [node profile](../performance/history/granite-selected-ops.csv.gz)
comes from a separate pass after warming each session with the prompt.
Budget zero selects CPU execution. Run `ops.py` directly on the compressed
CSV to group nodes by operation and execution device. Shares divide by
total measured node time for the same phase and budget. Times include
placement, runtime transfers, synchronization and release. They exclude
graph setup and final output export. Byte counts omit backend bookkeeping
such as the four-byte index error flag.

| Phase | Selected products | Calls | Total ms | Share | Host to device |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill | CPU | 72 | 3180.75 | 91.7% | 0 |
| Prefill | CUDA | 72 | 53.33 | 30.4% | 96 KiB |
| Decode | CPU | 9216 | 4784.96 | 65.6% | 0 |
| Decode | CUDA | 9216 | 401.81 | 13.7% | 96 KiB |

Every selected product ran on CUDA at 6 GiB. The uploads here fit the
indices alone. In decode, ordinary CUDA matrix products (24.4%) and
elementwise multiplication (18.9%) each took more time than selected
products. CPU concatenation accounted for another 12.9%.

### Constrained decode

A separate 512 MiB diagnostic used 128 prompt tokens, eight decode steps
and one timed pass. The [initial kernel](../performance/history/granite-streaming.json.gz)
streamed weights on every step. The [profile](../performance/history/granite-streaming.csv.gz)
recorded 34 GiB of uploads for selected products over eight steps.
Decode reached only 2.75 tok/s.

The [revised policy](../performance/history/granite-constrained.json.gz)
keeps multi-token prefill eligible for streaming and assigns only whole
expert groups that fit alongside dense weights to single-token CUDA work.
At 512 MiB the [profile](../performance/history/granite-constrained.csv.gz)
shows 72 CUDA products in prefill and all 576 decode products on the CPU,
with zero uploads for those decode products. Throughput reached 244.68
tok/s for prefill and 16.22 tok/s for decode. Use this short run to
diagnose repeated transfers. It has a different decode length from the
five-pass comparison.

## Granite fusion and KV updates

We repeated the [6 GiB comparison](#selected-expert-products) on the
RTX 4070 Ti SUPER and Core i7-14700KF. Run the same command including
`--profile` on both revisions with separate output paths. Each revision
uses one warmup and five timed passes with the same 128 prompt and 128
continuation tokens. The medians below use fresh measurements from
[878b5d4](../performance/history/granite-before-fusion.json.gz) and
[1261a70](../performance/history/granite-after-fusion.json.gz).
Both runs used llama.cpp `d3178706c` with all 25 layers on CUDA and
flash attention disabled. Only Tensor Engine had a 6 GiB budget.

| Implementation | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Tensor Engine CPU F32 | 36.52 | 36.55 | 17.29 | 17.95 |
| Tensor Engine mixed F32 | 700.55 | 871.19 | 41.63 | 64.49 |
| llama.cpp CUDA F32 | 9217.43 | 9225.60 | 281.19 | 281.09 |
| llama.cpp CUDA Q8_0 | 18529.09 | 18566.10 | 616.01 | 616.18 |

Mixed throughput improved by 24.4% for prefill and 54.9% for decode.
Decode p95 fell from 25.44 to 16.51 ms. At F32, llama.cpp remained
10.6× faster for prefill and 4.4× faster for decode. All F32 runs agreed
on all 129 predictions. Q8_0 differed at positions 11 and 110.

### Cache output and operation counts

The Rust session now returns only new K and V slices to the host. Each
token contributes 96 KiB across all layers. With 128 tokens already in
the cache, the original 128 decode steps returned 129 through 256 tokens
of KV per step. The new graph returns one token per step. This reduces
logical KV output from 2,310 MiB to 12 MiB. Attention still concatenates
each layer's context and transposes it. These calculated output sizes
exclude temporary copies, host buffer growth and device transfers.

The [before profile](../performance/history/granite-before-fusion.csv.gz)
and [after profile](../performance/history/granite-after-fusion.csv.gz)
measure separate warm passes. Each call counts one materialized operation.
Use `ops.py` to inspect them by phase, placement and operation. Node IDs
are specific to each revision's execution graph.

| CUDA operations | Prefill | Decode |
| --- | ---: | ---: |
| Before | 1286 | 170752 |
| After | 436 | 55808 |
| Of which fused | 169 | 21632 |

Each step uses 49 RMS normalizations, 48 rotary embeddings, 24 SiLU
products and 48 scaled residual additions. CPU concatenation fell from
377.47 to 107.48 ms across the decode pass. Both rotary fusion and KV
updates remove concatenations, so this comparison cannot isolate their
individual speedups. Ordinary CUDA matrix products now account for 36.8%
of profiled decode time, selected products for 20.6% and CPU transposes
for 12.2%.

## Dense CUDA products

We compared [12fd6b8](../performance/history/granite-before-gemv.json.gz)
with [9e53dae](../performance/history/granite-after-gemv.json.gz) on the
same RTX 4070 Ti SUPER and Core i7-14700KF. The [CUDA setup](#cuda-budget-sweep)
uses CUDA 13. Make cuBLAS visible to the dynamic loader. Run the following
on each revision with a different `TAG` and the same Granite 3.1 1B A400M
Instruct Q8_0 GGUF.

```bash
TAG=$(git rev-parse --short HEAD)
python3 benchmarks/granite/run.py "$MODEL" --llama-build "$BUILD" \
    --cuda-mib 6144 --prompt 128 --decode 128 --repeats 5 \
    --profile "$TAG.csv" --output "$TAG.json"
python3 benchmarks/granite/ops.py "$TAG.csv"
```

The table shows medians of five fixed-token passes after one warmup.
Tensor Engine used a 6 GiB logical device budget. llama.cpp `d3178706c`
offloaded 25/25 layers with F32 KV and flash attention disabled. The F32
runs expanded the same GGUF weights. Native Q8_0 kept the quantized weights.

| Implementation | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Tensor Engine CPU F32 | 36.26 | 36.13 | 17.94 | 17.92 |
| Tensor Engine mixed F32 | 869.84 | 902.32 | 64.30 | 83.63 |
| llama.cpp CUDA F32 | 9220.59 | 9217.11 | 281.11 | 281.07 |
| llama.cpp CUDA Q8_0 | 18608.85 | 18450.99 | 616.12 | 615.51 |

Mixed throughput rose **3.7% for prefill** and **30.1% for decode**.
Decode p95 fell from 16.55 to 12.95 ms. Across the five passes, mixed
decode ranged from 64.13 to 64.47 tok/s before and 83.47 to 84.02 after.
All F32 runs agreed on all 129 top-1 predictions. Native Q8_0 differed at
positions 11 and 110. At F32, llama.cpp remained 10.2× faster for prefill
and 3.4× faster for decode.

### Where the time went

The [before profile](../performance/history/granite-before-gemv.csv.gz)
and [after profile](../performance/history/granite-after-gemv.csv.gz)
each cover a separate warm pass. Times include runtime placement, transfers
and synchronization. Compare the old CUDA MatMul total with the sum of
GEMV and cuBLAS_SGEMM. Selected expert products are a separate series.

| Phase | Dense CUDA products | Before (ms) | After (ms) |
| --- | --- | ---: | ---: |
| Prefill | 120 SGEMMs and one last-token GEMV | 11.257 | 4.783 |
| Decode | 15,488 GEMVs | 709.824 | 254.359 |

Dense products took 7.8% of profiled prefill time and 36.7% of decode
time before this change. That difference helps explain the larger gain
in decode. Selected expert products still read a different matrix for
each token and choice. They accounted for 38.4% of prefill time and
27.0% of decode time after the change. CPU transposes accounted for
another 15.8% of decode time.

## Grouped expert products

We repeated the [dense CUDA benchmark](#dense-cuda-products) on the same
RTX 4070 Ti SUPER and Core i7-14700KF with Granite 3.1 1B A400M Instruct.
Use the command above on [860805a](../performance/history/granite-before-grouped.json.gz)
and [2220f95](../performance/history/granite-after-grouped.json.gz).
Each result is the median of five passes after one warmup, with the same
128 prompt and 128 fixed continuation tokens. Tensor Engine used a 6 GiB
logical device budget. llama.cpp `d3178706c` offloaded 25/25 layers with
F32 KV and flash attention disabled.

| Implementation | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Tensor Engine CPU F32 | 34.93 | 36.53 | 17.71 | 17.93 |
| Tensor Engine mixed F32 | 903.84 | 1123.72 | 83.14 | 83.50 |
| llama.cpp CUDA F32 | 9202.38 | 9210.99 | 280.95 | 281.02 |
| llama.cpp CUDA Q8_0 | 18401.65 | 18490.71 | 615.82 | 615.64 |

Mixed prefill throughput increased by 24.3%. Median prompt time fell
from 141.62 to 113.91 ms. Decode still uses the selected vector kernel.
All F32 predictions matched across both revisions and both engines
at all 129 positions. Native Q8_0 differed at positions 11 and 110.
At F32, llama.cpp remained 8.2× faster for prefill and 3.4× faster for decode.

### Expert projection times

The [before profile](../performance/history/granite-before-grouped.csv.gz)
and [after profile](../performance/history/granite-after-grouped.csv.gz)
cover separate warm passes. These wall times include routing within the
kernel, placement, transfers and synchronization. Each projection counts
once regardless of how many experts receive rows.

| Phase | Projections | Before (ms) | After (ms) | Implementation after |
| --- | ---: | ---: | ---: | --- |
| Prefill | 72 | 53.651 | 26.527 | GroupedExpertGEMM |
| Decode | 9,216 | 396.191 | 392.069 | SelectedMatMul |

Grouping cut the prefill projection time by 50.6%. Each layer routed
1,024 pairs across 32 experts, averaging 32 rows per expert. The
[grouped kernel](../../tensor-engine-llm/README.md#grouped-expert-products)
reuses weight tiles across rows. The runtime recorded the same 66.7 MiB
of uploads and 163.1 MiB of downloads in both prefill profiles. These
counts measure transfers between host and device. They do not measure
reads of resident weights from GPU memory.

## Expert weighting and residual addition

We measured [2d1c538](../performance/history/granite-after-expert-residual.json.gz)
on the RTX 4070 Ti SUPER and Core i7-14700KF. The GPU budget was 6 GiB.
We used the [saved grouped run](../performance/history/granite-after-grouped.json.gz)
from `2220f95` for the previous Tensor Engine rate and the CPU and llama.cpp
controls. Rates are medians of five passes after one warmup with 128
prompt tokens and 128 fixed continuation tokens. The reference used
llama.cpp `d3178706c` with 25/25 layers on CUDA, F32 KV and flash attention
disabled.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Tensor Engine CPU F32 (saved) | 36.53 | 17.93 |
| Tensor Engine mixed F32 before (saved) | 1123.72 | 83.50 |
| Tensor Engine mixed F32 after | 1515.40 | 84.92 |
| llama.cpp CUDA F32 (saved) | 9210.99 | 281.02 |
| llama.cpp CUDA Q8_0 (saved) | 18490.71 | 615.64 |

Prefill improved by 34.9% and median prompt time fell from 113.91 to
84.47 ms. Decode changed by 1.7%. Individual decode rates ranged from
83.34 to 83.71 tok/s before and 83.63 to 85.84 after. The ranges overlap,
and the runs were taken at different times. All 129 top-1 predictions
matched the saved F32 CPU and llama.cpp results.

The [original profile](../performance/history/granite-after-grouped.csv.gz)
measured CPU Mul and ReduceSum followed by the CUDA feed-forward Residual.
The [new profile](../performance/history/granite-after-expert-residual.csv.gz)
records these together as [ExpertResidual](../../tensor-engine-llm/README.md#expert-weighting-and-residual-addition).
The table sums just those operations across the 24 layers and excludes
the attention residual. The profiles cover separate warm passes and
include placement, synchronization and runtime transfers.

| Phase | Calls before → after | Time before → after | Host to device | Device to host |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 72 → 24 | 26.112 → 0.373 ms | 12 MiB → 96 KiB | 96 MiB → 0 |
| Decode | 9216 → 3072 | 82.379 → 37.403 ms | 12 MiB → 96 KiB | 96 MiB → 0 |

For the entire graph, device-to-host traffic fell from 163.06 to 67.06 MiB
in prefill and from 198.97 to 102.97 MiB in decode. The fused kernel
uploads only the routing probabilities when the down projection and
residual are already on the device.

### Reuse saved controls

For CUDA-only changes, use the [CUDA setup](#cuda-budget-sweep) with a
matching full report. The following command measures the changed Tensor
Engine GPU path and collects its profile. It skips CPU and llama.cpp
execution. Use the latest saved GPU report as the comparison baseline
and a full report as the source of the controls.

```bash
REF=benchmarks/performance/history/granite-after-grouped.json.gz
python3 benchmarks/granite/run.py "$MODEL" --llama-build "$BUILD" \
    --cuda-mib 6144 --prompt 128 --decode 128 --repeats 5 \
    --reuse-reference "$REF" --profile expert.csv --output expert.json
python3 benchmarks/performance/compare.py "$REF" expert.json
python3 benchmarks/granite/ops.py expert.csv
```

The runner checks the model hash, token IDs, lengths, repeats, warmups,
hardware, budget, thread count, KV type and llama.cpp build identifiers.
It copies the controls into the report and records their source in
`metadata.reference_revision`. The comparison prints that revision.
Use a clean full report as the source to avoid chaining copied results.
Omit `--reuse-reference` to refresh the controls when the workload or
reference implementation changes.

## Resident KV and CUDA attention

We measured only [PR #28](../performance/history/granite-after-attention.json.gz)
(`330db32`) on black with an RTX 4070 Ti SUPER, Core i7-14700KF and
6 GiB Tensor Engine budget. We compared the [PR #27 report](../performance/history/granite-after-expert-residual.json.gz)
(`2d1c538`) and [saved controls](../performance/history/granite-after-grouped.json.gz)
(`2220f95`). Each rate is the median of five passes after one warmup
with the same 128 prompt and 128 continuation tokens. llama.cpp
`d3178706c` offloaded 25/25 layers with F32 KV and flash attention
disabled. F32 uses expanded weights. Q8_0 keeps the original quantization.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Tensor Engine PR #27 F32 (saved) | 1515.40 | 84.92 |
| Tensor Engine PR #28 F32 | 3473.71 | 134.50 |
| llama.cpp CUDA F32 (saved) | 9210.99 | 281.02 |
| llama.cpp CUDA Q8_0 (saved) | 18490.71 | 615.64 |

Prefill improved by 129.2% and decode by 58.4% over PR #27. Decode p95
fell from 12.81 to 7.59 ms. All 129 top-1 predictions matched PR #27,
CPU and llama.cpp F32. The saved Q8_0 run differed in two positions.
These comparisons span separate runs on the same machine.

The [resident cache](../../tensor-engine-llm/README.md#resident-kv-and-cuda-attention)
uses 12 MiB at 128 tokens and 24 MiB at 256. The first decode step
copies the prompt prefix once on the GPU when capacity doubles.
The [PR #27 profile](../performance/history/granite-after-expert-residual.csv.gz)
and [PR #28 profile](../performance/history/granite-after-attention.csv.gz)
count runtime transfers over separate warm passes. They exclude cache
management outside graph execution and device-to-device copies.

| Phase | Host to device, MiB (PR #27 → PR #28) | Device to host, MiB (PR #27 → PR #28) |
| --- | ---: | ---: |
| Prefill | 54.79 → 0.72 | 67.06 → 1.06 |
| Decode | 67.41 → 1.22 | 102.97 → 24.88 |

`CudaAttention` ran 24 times in prefill (1.327 ms) and 3072 times in
decode (98.842 ms), with no downloads attributed to those calls.
The largest remaining costs were grouped expert products in prefill
(72.1% of profiled time) and selected expert products plus dense GEMV
in decode (44.5% and 26.2%). CPU top-k selection accounted for 24.38 MiB
of decode downloads.

## Expert kernel optimization

We measured [PR #29](../performance/history/granite-after-fast-experts.json.gz)
(`d2f57e7`) on black with an RTX 4070 Ti SUPER, Core i7-14700KF and
a 6 GiB Tensor Engine budget. We reused [PR #28](../performance/history/granite-after-attention.json.gz)
(`330db32`) and the [llama.cpp controls](../performance/history/granite-after-grouped.json.gz)
from `2220f95`. All rates are medians of five passes after one warmup,
with the same 128 prompt and 128 continuation tokens. llama.cpp
`d3178706c` offloaded 25/25 layers with F32 KV and flash attention
disabled. Q8_0 uses quantized weights and differs from F32 in two
predictions.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Tensor Engine PR #28 F32 (saved) | 3473.71 | 134.50 |
| Tensor Engine PR #29 F32 | 6215.56 | 146.76 |
| llama.cpp CUDA F32 (saved) | 9210.99 | 281.02 |
| llama.cpp CUDA Q8_0 (saved) | 18490.71 | 615.64 |

Prefill improved by 78.9% and decode by 9.1%. Median first-token latency
fell from 36.85 to 20.59 ms. Decode p95 fell from 7.59 to 6.96 ms.
All 129 top-1 predictions matched PR #28, CPU and llama.cpp F32.
The runs took place at different times. Decode ranged from 134.26 to
134.66 tok/s in PR #28 and 146.54 to 147.02 tok/s in PR #29.

The [PR #28 profile](../performance/history/granite-after-attention.csv.gz)
and [PR #29 profile](../performance/history/granite-after-fast-experts.csv.gz)
cover separate warm passes. Times include runtime placement, transfers
and synchronization. Call counts stayed the same.

| Phase | Operation | Calls | PR #28 ms | PR #29 ms | Time saved |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill | GroupedExpertGEMM | 72 | 26.111 | 10.027 | 61.6% |
| Decode | SelectedMatMul | 9216 | 401.830 | 324.005 | 19.4% |

The [grouped kernel](../../tensor-engine-llm/README.md#grouped-expert-products)
shares work on busy experts across more blocks. It still accounts for
50.1% of profiled prefill. The specialized decode kernel unrolls loads
and avoids a host index status check per projection. Selected products
and dense GEMV account for 39.2% and 28.8% of profiled decode.

## Ordered CUDA execution and decode fusion

We measured only [PR #30](../performance/history/granite-after-decode-stream.json.gz)
(`f4d78b5`) on black with an RTX 4070 Ti SUPER, Core i7-14700KF and
a 6 GiB Tensor Engine budget. We reused [PR #29](../performance/history/granite-after-fast-experts.json.gz)
(`d2f57e7`) and the [saved controls](../performance/history/granite-after-grouped.json.gz)
from `2220f95`. The Granite 3.1 1B A400M workload used the same 128 prompt
and 128 continuation tokens, one warmup and five measured passes. The
table gives median rates. llama.cpp `d3178706c` used CUDA on 25/25 layers,
F32 KV and flash attention disabled.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Tensor Engine PR #29 F32 (saved) | 6215.56 | 146.76 |
| Tensor Engine PR #30 F32 | 6764.64 | 183.27 |
| llama.cpp CUDA F32 (saved) | 9210.99 | 281.02 |
| llama.cpp CUDA Q8_0 (saved) | 18490.71 | 615.64 |

Prefill improved by 8.8% and decode by 24.9%. Median first-token latency
fell from 20.59 to 18.92 ms and decode p95 from 6.96 to 5.59 ms.
Decode ranged from 146.54 to 147.02 tok/s in PR #29 and 183.09 to
183.40 tok/s in PR #30. The runs took place at different times.
All 129 top-1 predictions matched PR #29 and both F32 references.
The saved Q8_0 run differed in two positions.

The [PR #29 profile](../performance/history/granite-after-fast-experts.csv.gz)
and [PR #30 profile](../performance/history/granite-after-decode-stream.csv.gz)
cover separate warm decode passes. The expert comparison includes gate,
up, activation and down in both versions.

| Decode operations | Calls, PR #29 → PR #30 | Time, PR #29 → PR #30 |
| --- | ---: | ---: |
| Expert projections and activation | 12288 → 6144 | 347.327 → 303.843 ms |
| Dense GEMV | 15488 → 15488 | 237.705 → 225.747 ms |

[ExpertGateUp](../../tensor-engine-llm/README.md#grouped-expert-products)
replaces three launches with one in each of 24 layers, saving 48 launches
per token. Dense GEMV issues independent weight loads ahead of arithmetic.
The profile includes synchronization per operation. Throughput runs use
[ordered execution](../../tensor-engine-runtime/docs/memory-management.md#ordered-device-execution)
and can submit consecutive kernels without a host wait. These profiles
cannot isolate the savings from queueing or measure physical DRAM bandwidth.

## CUDA routing and token selection

We measured only [PR #31](../performance/history/granite-after-routing.json.gz)
(`0e2c16c`) on black with an RTX 4070 Ti SUPER, Core i7-14700KF and
a 6 GiB Tensor Engine budget. We reused [PR #30](../performance/history/granite-after-decode-stream.json.gz)
(`f4d78b5`) and the [saved controls](../performance/history/granite-after-grouped.json.gz)
from `2220f95`. All rates are medians of five passes after one warmup
using the same Granite 3.1 1B A400M prompt and continuation of 128 tokens
each. llama.cpp `d3178706c` used CUDA on 25/25 layers, F32 KV and flash
attention disabled.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Tensor Engine PR #30 F32 (saved) | 6764.64 | 183.27 |
| Tensor Engine PR #31 F32 | 7794.51 | 200.48 |
| llama.cpp CUDA F32 (saved) | 9210.99 | 281.02 |
| llama.cpp CUDA Q8_0 (saved) | 18490.71 | 615.64 |

Prefill improved by 15.2% and decode by 9.4%. Median first-token latency
fell from 18.92 to 16.42 ms and decode p95 from 5.59 to 5.14 ms.
The runs took place at different times. Decode ranged from 183.09 to
183.40 tok/s in PR #30 and 200.33 to 200.62 tok/s in PR #31.
All 129 predictions matched PR #30 and both F32 references. The saved
Q8_0 run differed in two positions.

The [PR #30 profile](../performance/history/granite-after-decode-stream.csv.gz)
and [PR #31 profile](../performance/history/granite-after-routing.csv.gz)
count runtime transfers during separate warm passes. Each row covers
the full phase. The profiler synchronizes after each operation, while
the throughput runs use ordered submission.

| Phase | CPU → GPU bytes, PR #30 → PR #31 | GPU → CPU bytes, PR #30 → PR #31 |
| --- | ---: | ---: |
| Prefill | 757,760 → 557,056 | 1,114,124 → 0 |
| Decode | 1,277,952 → 557,056 | 26,084,864 → 0 |

[CUDA routing](../../tensor-engine-llm/README.md#cuda-routing-and-token-selection)
keeps the selected expert IDs and probabilities on the device across
24 layers. Each decode step eliminates 24 router downloads, one hidden
state download and one vocabulary download. The final four-byte prediction
transfer per step falls outside the node profile. The remaining profiled
uploads carry input embeddings and rotary tables. The profile excludes
backend-internal copies and does not count synchronization calls.

## CUDA Graphs and device inputs

We measured only [PR #32](../performance/history/granite-after-cuda-graphs.json.gz)
(`4bafd78`) on black with an RTX 4070 Ti SUPER, Core i7-14700KF and
a 6 GiB Tensor Engine budget. We reused [PR #31](../performance/history/granite-after-routing.json.gz)
(`0e2c16c`) and the [saved llama.cpp controls](../performance/history/granite-after-grouped.json.gz)
from `2220f95`. The workload used the same Granite 3.1 1B A400M prompt
and continuation of 128 tokens each. Rates are medians of five passes
after one warmup. llama.cpp `d3178706c` used CUDA on 25/25 layers with
F32 KV and flash attention disabled.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Tensor Engine PR #31 F32 (saved) | 7794.51 | 200.48 |
| Tensor Engine PR #32 F32 | 8524.96 | 246.40 |
| llama.cpp CUDA F32 (saved) | 9210.99 | 281.02 |
| llama.cpp CUDA Q8_0 (saved) | 18490.71 | 615.64 |

Prefill improved by 9.4% and decode by 22.9%. Median first-token latency
fell from 16.42 to 15.01 ms and decode p95 from 5.14 to 4.21 ms.
Decode ranged from 246.39 to 246.48 tok/s across the five PR #32 passes.
All 129 predictions matched PR #31 and both F32 references. The saved
Q8_0 run differed in two positions. The runs took place at different times.

### Replay and transfers

The measured GPU series records five `graph_captures` and 640
`graph_launches`, excluding warmup. Each sequence reset released the
previous graph. The first decode step grew KV from 128 to 256 slots
and captured the graph. That step took 4.45 ms at the median, including
growth, capture and launch. The other 127 steps per pass reused the graph
and took 4.06 ms at the pooled median. Prefill uses ordinary submission.
These runs measure the combined change and cannot isolate the speedup
from graph replay alone.

| Host input payload per phase | PR #31 | PR #32 |
| --- | ---: | ---: |
| Prefill, 128 IDs | 557,056 bytes | 512 bytes |
| Decode, 128 steps | 557,056 bytes | 1,024 bytes |

The [PR #31 profile](../performance/history/granite-after-routing.csv.gz)
attributes 524,288 bytes per phase to embeddings and 32,768 to rotary
tables. The [PR #32 profile](../performance/history/granite-after-cuda-graphs.csv.gz)
shows only 512 bytes of token IDs in each phase. Per-node profiling disables
replay, so the position is a kernel argument in that trace. For timed
[graph execution](../../tensor-engine-llm/README.md#cuda-graphs-for-decode)
the decode payload above is calculated from the two UInt32 inputs per
launch, including the position. Both paths return one four-byte prediction
per step. These figures exclude driver traffic and device-local copies.

## Resident Q8_0 weights

On black, [PR #36 with Tensor Cores](../performance/history/granite-after-q8-mma.json.gz)
(`6a6662c`) improved prefill by **51.3%** and decode by **93.8%** over
[PR #32](../performance/history/granite-after-cuda-graphs.json.gz).
It retained the **73.4%** weight reduction of the
[initial Q8 implementation](../performance/history/granite-after-q8.json.gz)
(`279f36e`). Only the revised PR #36 path was timed again. PR #36 includes
changes through `develop` at `939a074`. Both PR #36 versions use the
[saved llama.cpp controls](../performance/history/granite-after-grouped.json.gz).

| Implementation | Prefill tok/s | Decode tok/s | Cached weights |
| --- | ---: | ---: | ---: |
| Tensor Engine PR #32 F32 (saved) | 8524.96 | 246.40 | 4.97 GiB |
| Tensor Engine PR #36 initial Q8_0 (saved) | 6157.61 | 477.62 | 1.32 GiB |
| Tensor Engine PR #36 revised Q8_0 | 12895.17 | 477.58 | 1.32 GiB |
| llama.cpp CUDA F32 (saved) | 9210.99 | 281.02 | — |
| llama.cpp CUDA Q8_0 (saved) | 18490.71 | 615.64 | — |

Granite 3.1 1B A400M ran on an RTX 4070 Ti SUPER with a Core i7-14700KF.
The Tensor Engine budget was 6 GiB. Each pass replayed 128 prompt tokens
and 128 fixed decode inputs. Rates are medians of five passes after one
warmup. All runs used F32 KV. llama.cpp `d3178706c` offloaded all 25
layers with flash attention disabled.

First-token latency fell from 20.79 ms in the initial Q8 path to 9.93 ms
in the revision. Decode p95 stayed at 2.25 ms. The five measured sequences
captured five graphs and launched them 640 times. Cached weights stayed at
1,420,500,160 bytes throughout, down from 5,338,513,408 bytes in PR #32.
This excludes KV, scratch and driver allocations. All 129 top-1 predictions
matched both earlier engine runs and both F32 controls. Native llama.cpp
Q8_0 differed at positions 11 and 110.

### Prefill kernel profile

Nsight Systems 2025.5.2 recorded both Q8 implementations in separate
profiling runs. Each entry sums CUDA kernel durations per prompt and
averages two prompts after warmup. These times exclude gaps between
kernels and differ from the end-to-end measurements above.

| Operation | Calls | [Initial ms](../performance/history/granite-q8-base.csv.gz) | [Revised ms](../performance/history/granite-q8-mma.csv.gz) |
| --- | ---: | ---: | ---: |
| Expert gate, up and down | 72 | 12.815 | 5.834 |
| Dense attention projections | 96 | 6.466 | 1.572 |
| Causal attention | 24 | 1.159 | 1.149 |
| Router product | 24 | 0.294 | 0.293 |
| All kernels | 413 | 21.330 | 9.441 |

The initial Q8 matrix kernel consumed 90.4% of kernel time. It unpacked
weight tiles into shared memory and performed scalar F32 multiply-adds.
For context, the [PR #32 operator profile](../performance/history/granite-after-cuda-graphs.csv.gz)
recorded 9.921 ms for grouped products and 2.931 ms for cuBLAS SGEMM
including routers. That profile includes per-operation synchronization,
so the two profiling methods are not directly comparable.

The [revised kernel](../../tensor-engine-llm/README.md#resident-q8_0-weights)
uses register fragments and FP16 Tensor Core inputs with F32 accumulation.
Dense tiles shrink from 32 × 64 to 32 × 32 to double the number of blocks.
Expert tiles remain 32 × 64. Together these changes saved 11.87 ms in the
two matrix groups. The trace cannot separate their individual effects.
Decode still uses the original Q8 vector kernels.

### Comparison with llama.cpp CUDA

The revised path reached 69.7% of the native llama.cpp Q8_0 prefill rate
and 77.6% of its decode rate. The following comparison uses the source at
the recorded revision. The saved controls contain no kernel trace, so
individual fusion decisions and their contributions to the gap are unknown.

- **Prefill.** llama.cpp [quantizes activations to Q8_1](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/src/ggml-cuda/mmq.cu#L294-L299)
  and supports [integer Tensor Core products](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/src/ggml-cuda/mmq.cuh#L810-L815).
  PR #36 converts the original codes and activations to FP16 in registers.
- **Experts.** llama.cpp [builds tile and row maps](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/src/ggml-cuda/mmq.cu#L327-L378)
  and can quantize a broadcast input once per token within a product.
  It [checks whether gate, up and GLU fusion is efficient](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/src/ggml-cuda/fusion.cu#L291-L307).
  PR #36 recomputes row lists per block and launches gate, up and SiLU
  separately during prefill. These products remain the largest cost.
- **Decode.** llama.cpp's [quantized vector path](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/src/ggml-cuda/mmvq.cu#L1688)
  uses [four-way integer dot products](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/src/ggml-cuda/vecdotq.cuh#L246-L258)
  and both block scales. PR #36 multiplies scaled codes by F32 activations
  and combines gate, up and SiLU during decode.

### Reproduce the measurements

Use a matching full reference report for the CUDA-only benchmark. The
runner checks the model, inputs, hardware, budgets and llama.cpp version.
The packed session does not support per-node CSV profiling.

```bash
python3 benchmarks/granite/run.py "$MODEL" --llama-build "$BUILD" \
    --cuda-mib 6144 --prompt 128 --decode 128 --repeats 5 --q8 \
    --reuse-reference benchmarks/performance/history/granite-after-grouped.json.gz \
    --output granite-q8.json
python3 benchmarks/performance/compare.py \
    benchmarks/performance/history/granite-after-cuda-graphs.json.gz granite-q8.json
```

For a separate kernel trace, build the CUDA example and prepare a packed
model in `$PACKED` as described in the [LLM guide](../../tensor-engine-llm/README.md#resident-q8_0-weights).
Run the following for each binary with a fresh trace name. The extractor
selects multi-token calls between embedding and top-1 and skips warmup.
Group `q8_matrix` by `grid_y` (1 for dense and 32 for experts on this model).

```bash
IDS=$(python3 -c 'print(*open("benchmarks/granite/tokens.txt").read().split()[:129])')
GRANITE_CUDA_MIB=6144 GRANITE_CUDA_ONLY=1 nsys profile --sample=none \
    --cpuctxsw=none --trace=cuda --export=sqlite -o trace \
    target/release/examples/granite --benchmark "$PACKED" 2 128 $IDS < "$PACKED/weights.bin"
python3 benchmarks/granite/q8_profile.py trace.sqlite > kernels.csv
```

## Q8_1 activations

[PR #37](../performance/history/granite-after-q81-swiglu.json.gz) (`bacb514`)
improved prefill by **20.9%** and decode by **5.7%** over
[PR #36](../performance/history/granite-after-q8-mma.json.gz). Only the
new path was timed on black. The [llama.cpp controls](../performance/history/granite-after-grouped.json.gz)
use revision `d3178706c` with 25/25 CUDA layers, flash attention disabled
and F32 KV. All runs used the same Granite 3.1 1B A400M GGUF, RTX 4070 Ti
SUPER and fixed 128 prompt plus 128 decode tokens. The rates are medians
of five passes after one warmup. Tensor Engine had a 6 GiB budget.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| PR #36 Q8_0 (saved) | 12895.17 | 477.58 |
| PR #37 before tile reuse | 13978.47 | 504.99 |
| PR #37 Q8_0 × Q8_1 with tile reuse | 15311.44 | 504.71 |
| PR #37 with tile reuse and fused SwiGLU packing | 15584.01 | 504.98 |
| llama.cpp CUDA F32 (saved) | 9210.99 | 281.02 |
| llama.cpp CUDA Q8_0 (saved) | 18490.71 | 615.64 |

The new path reached 84.3% of native llama.cpp Q8_0 prefill and 82.0%
of its decode rate. First-token latency fell from 9.93 to 8.21 ms and
decode p95 from 2.25 to 2.13 ms. Each measured pass captured one graph
and launched it 128 times. Cached weights remained at 1,420,500,160 bytes.
The additional reusable activation workspace takes 576 KiB for this
prompt and 4.5 KiB for one decode step. The prompt also needs 8.5 KiB
for routing tiles. These figures exclude the KV
cache, other scratch and driver allocations.

Predictions were stable across all five passes. At position 11 PR #37
predicted token 326 and PR #36 predicted 544. At position 110 PR #37
predicted 31 and native llama.cpp predicted 4253. Each comparison matched
128 of 129 predictions. Fixed-input agreement does not measure perplexity
or free-running generation quality.

Following the [ggml CUDA row mapping approach](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/src/ggml-cuda/mmid.cu#L74-L88),
PR #37 builds a compact list of rows for each expert once per layer.
Gate, up and down share 32-row tile descriptors within each chunk of
1,024 routes. This is an independent implementation inside
`tensor-engine-llm`. It has no ggml dependency. Compared with the
[initial PR #37 run](../performance/history/granite-after-q81.json.gz),
tile reuse improved prefill by 9.5% with identical predictions.

The [tile reuse kernel trace](../performance/history/granite-q81-tiles.csv.gz)
shows 0.872 ms for dense projections, 4.586 ms for expert products
and 0.053 ms for route preparation. The [initial trace](../performance/history/granite-q81.csv.gz)
recorded 5.420 ms for expert products including repeated route scans.
[PR #36](../performance/history/granite-q8-mma.csv.gz) took 5.834 ms.
These are means of two profiled prompts after warmup. The remaining
gap to llama.cpp cannot be attributed to one kernel from end-to-end
controls alone.

The final version fuses SwiGLU with Q8_1 packing. Compared with
[tile reuse alone](../performance/history/granite-after-q81-tiles.json.gz),
prefill rose another 1.8% and all predictions matched. The trace above
predates this fusion. It eliminates one launch per layer and the
1024 × 512 F32 intermediate, saving 2 MiB of reusable scratch and
96 MiB of logical writes and reads across 24 layers per prompt.
This calculation excludes the effects of hardware caching.

Use the same packed weights as PR #36. The runner selects the
[integer session](../../tensor-engine-llm/README.md#integer-matrix-products)
with `--q81`. For the separate Nsight command above set
`GRANITE_Q81=1` and group `q81_matrix` by `grid_y`.

```bash
python3 benchmarks/granite/run.py "$MODEL" --llama-build "$BUILD" \
    --cuda-mib 6144 --prompt 128 --decode 128 --repeats 5 --q81 \
    --reuse-reference benchmarks/performance/history/granite-after-grouped.json.gz \
    --output granite-q81.json
python3 benchmarks/performance/compare.py \
    benchmarks/performance/history/granite-after-q8-mma.json.gz granite-q81.json
```

## PR #38 CUDA profile

**Prefill is limited primarily by expert products. Decode loses time in
attention and routing.** On black, Tensor Engine actually spent less time
in decode expert kernels than llama.cpp. Optimizing the same operation for
both phases would miss the largest decode cost.

We profiled the merged PR #37 engine (`ee0e6b2`) and native CUDA llama.cpp
(`d3178706c`) on the same RTX 4070 Ti SUPER with driver 595.112.07, using
the Q8_0 GGUF and 256 input IDs from the [PR #37 report](../performance/history/granite-after-q81-swiglu.json.gz).
Tensor Engine used Q8_1 activations and a 6 GiB budget. llama.cpp offloaded
25/25 layers with flash attention disabled. Both used F32 KV. Every
driver invocation performed a full warmup followed by one marked pass.
The Systems runs reproduced all 129 predictions of their respective
saved runs, differing from each other at position 110.

### Where the time goes

[Nsight Systems 2025.5.2 timeline](../performance/history/granite-pr38/timeline.csv.gz)
uses CUDA Graph node tracing and NVTX ranges. Times are microseconds
per 128-token prompt and means per decode token across 128 calls,
including the first capture. Positive differences favor llama.cpp.
Profiling adds overhead. Keep the [unprofiled throughput](#q8_1-activations)
as the speed reference.

| Kernel family | Engine prompt | llama prompt | Difference | Engine decode | llama decode | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expert products and preparation | 4639.9 | 2878.8 | +1761.1 | 593.0 | 627.4 | −34.4 |
| Attention, RoPE and KV | 1119.0 | 774.0 | +345.1 | 596.6 | 231.7 | +364.9 |
| Router and top-k | 352.8 | 154.2 | +198.6 | 298.6 | 88.2 | +210.3 |
| Dense and vocabulary products | 931.2 | 1426.4 | −495.2 | 268.0 | 334.9 | −66.9 |
| Normalization and other packing | 215.2 | 217.3 | −2.1 | 185.3 | 156.6 | +28.7 |
| Remaining kernels | 115.9 | 239.0 | −123.1 | 54.0 | 125.4 | −71.4 |
| Time covered by any kernel | 7373.9 | 5689.7 | +1684.3 | 1995.4 | 1564.1 | +431.3 |
| Time outside kernels | 1320.7 | 1608.4 | −287.7 | 171.5 | 253.2 | −81.7 |
| Total marked time | 8694.6 | 7298.0 | +1396.6 | 2166.9 | 1817.2 | +349.6 |

Families sum kernel durations. Covered time uses the union of intervals
to avoid double-counting small overlaps. Outside time includes copies,
host work, synchronization and gaps. It cannot be attributed solely to
launch latency. The engine launched 461 versus 892 kernels per prompt
and 365 versus 655 per decode call. The smaller launch count did not
translate to shorter GPU execution.

### What the counters show

[Nsight Compute 2025.4.1 counters](../performance/history/granite-pr38/counters.csv.gz)
sample the first matching launch per configuration in the marked prompt
and decode step 64 (192 visible tokens). The table uses cache flushing
between replay passes. Tensor pipe activity is relative to peak during
active cycles, DRAM throughput to peak over elapsed cycles. Long
scoreboard is the warp stall ratio per active issue for dependencies
on L1TEX operations. These are individual samples, not layer averages.

| Sample and grid | Registers/thread | Occupancy % | Tensor % | DRAM % | L2 hit % | Long scoreboard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine gate or up, 8 × 64 | 96 | 32.8 | 6.7 | 43.0 | 50.1 | 21.48 |
| llama fused gate/up, 64 × 8 | 226 | 16.7 | 13.3 | 79.0 | 52.1 | 2.05 |
| Engine down, 16 × 64 | 96 | 31.7 | 9.3 | 65.1 | 53.6 | 13.95 |
| llama down, 512 × 1 | 154 | 16.6 | 12.6 | 73.3 | 54.3 | 1.84 |
| Engine decode gate/up, 128 × 8 | 42 | 66.7 | 0 | 84.0 | 3.4 | 84.27 |
| llama decode gate/up, 512 × 8 | 56 | 63.6 | 0 | 81.3 | 3.1 | 21.78 |
| Engine decode attention, 16 × 1 | 39 | 16.6 | 0 | 5.0 | 53.3 | 16.99 |
| Engine decode router, 1 × 1 | 34 | 16.6 | 0 | 2.0 | 21.0 | 12.11 |

**Prefill.** The trace shows two separate gate and up products per
engine layer (48 calls, 3.316 ms). llama.cpp uses 23 fused matrix launches
(1.662 ms) and switches to a single-row vector product for the last layer
after gathering the last token. Its recorded MMQ specialization has the
[fusion flag](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/src/ggml-cuda/mmq.cuh#L1048-L1052)
enabled. The engine runs all 128 rows through the last FFN. Even excluding
the last layer, the engine's first 23 gate/up pairs took about 3.17 ms.
The lower tensor activity and higher dependency stalls point to tile
loading and reuse as priorities. Occupancy alone would predict the wrong
winner. These captures cannot isolate the gains from fusion, tile layout
and scheduling separately.

**Decode attention.** The engine runs one 256-thread block per query head.
Only 16 blocks can run across 66 SMs. For head width 64 just four workers
per feature accumulate the values along the sequence. At step 64 each
worker covers 48 positions. The engine's causal kernel alone grew from
438 to 696 µs per token between the first and last 32 decode calls.
llama.cpp's entire attention family stayed near 232 µs. Its two matrix
vector launches at step 64 used grids of 256 × 16 and 64 × 16 with a
separate softmax. Evaluate splitting the KV axis and merging partial
softmax results before adding more fusion.

**Decode routing.** The engine uses a single block for 32 logits. Each
thread accumulates 128 terms serially for width 1024. This product took
237 µs across 24 layers at step 64, versus 38 µs for llama.cpp's 32-block
router. Try one block per output with a parallel reduction. Decode expert
products already achieved similar DRAM throughput on both sides. Additional
DP4A work has lower priority for this workload.

### Replay and compare

The [profile scripts](https://github.com/knoguchi/tensor-engine/tree/1249fc7a8a384f7c1b6c8c4b0bd41dd93c36f700/benchmarks/granite/nsight)
instrument disposable copies of both drivers. The normal benchmark and
inference binaries stay unchanged. Reproduce on Linux with the CUDA
toolkit in `/usr/local/cuda`, both profilers on PATH, gguf and NumPy
installed and the same llama.cpp build. Set absolute `M` and `B` paths
for the model and CMake build. The default revision is the measured
engine. Set `REVISION` to another local commit for a comparison.

```bash
scripts="$PWD/benchmarks/granite/nsight"
baseline="$PWD/benchmarks/performance/history/granite-pr38"
python3 "$scripts/report.py" "$baseline" --counters all
cd "$(mktemp -d)"
bash "$scripts/replay.sh"
python3 "$scripts/report.py" export --counters all
```

The default uses ordinary user permissions. On black the driver restricts
GPU counters to administrators. Only on a trusted checkout with trusted
binaries, libraries and input files, `NCU_ADMIN=1` runs the Compute profiler
and its targets via noninteractive sudo. No driver configuration changes
are needed. Both cache settings are saved. With `none`, replay can leave
data in L2 (98.9% hits for the engine decode gate/up sample versus 3.4%
after flushing). Neither condition measures normal end-to-end bandwidth.

The portable exports preserve launch geometry, kernel names, counts,
per-step durations and hardware metrics with a units row. The
[attribution rules](https://github.com/knoguchi/tensor-engine/blob/1249fc7a8a384f7c1b6c8c4b0bd41dd93c36f700/benchmarks/granite/nsight/extract.py)
are specific to this model and revision. They include expert input packing
in the expert family and keep weighted reduction with residuals in other
kernels. Check the launch sequence again if shapes or kernel names change.

## Comparing split decode attention with PR #38

Use the PR #38 environment above and a fresh directory. In engine-only
mode the profiler measures the current commit by default and reads the
previous engine timings from the saved PR #38 timeline. It runs no
llama.cpp inference.

```bash
scripts="$PWD/benchmarks/granite/nsight"
baseline="$PWD/benchmarks/performance/history/granite-pr38"
cd "$(mktemp -d)"
ENGINE_ONLY=1 bash "$scripts/replay.sh"
python3 "$scripts/report.py" export --baseline "$baseline"
```

Compare the full attention family, including both `attention_split` and
`attention_merge`, with the previous family including `causal_attention`.
Check the first and last 32 decode steps separately to see how cost grows
with the visible prefix. PR #38 averaged 467.48 and 725.29 microseconds
respectively. Check wall time as well, since the merge adds a launch per
layer. Use the uninstrumented benchmark for throughput.

## PR #44 results on black

[PR #44 at 1a82e1c](../performance/history/granite-after-split.json.gz)
ran on the RTX 4070 Ti SUPER with 6144 MiB, Q8_0 weights, Q8_1 activations
and F32 KV. Rates are medians of five uninstrumented passes after one
warmup with the same 128 prompt and 128 decode tokens. The controls
come from [PR #37](../performance/history/granite-after-q81-swiglu.json.gz)
and its saved llama.cpp CUDA reference (flash attention disabled).

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| PR #37 | 15584.01 | 504.98 |
| PR #44 | 15717.63 | 646.01 |
| llama.cpp native Q8_0 | 18490.71 | 615.64 |

Decode increased 27.9% over PR #37 and exceeded this llama.cpp configuration
by 4.9%. Prefill remained 15.0% behind llama.cpp. The 0.9% prefill increase
over PR #37 is small and the prompt kernel did not change. Decode p95
was 1.55 ms. Each pass captured one graph and launched it 128 times.

### Where decode time changed

The [Systems timeline](../performance/history/granite-pr44/timeline.csv.gz)
covers one marked pass. Times below are mean microseconds per decode
step, including the first capture. Compare these with the saved PR #38
profile separately from the throughput measurements.

| Component | PR #38 | PR #44 |
| --- | ---: | ---: |
| Attention kernel or split plus merge | 567.28 | 137.36 |
| Attention including rotary table and KV append | 596.61 | 166.54 |
| Same family, first 32 steps | 467.48 | 160.77 |
| Same family, last 32 steps | 725.29 | 171.11 |
| Expert products and preparation | 593.04 | 592.96 |
| Time covered by kernels | 1995.39 | 1563.38 |
| Time outside kernels | 171.49 | 181.63 |
| Total marked time | 2166.88 | 1745.00 |

The split took 106.28 µs and the merge 31.08 µs. The extra 24 launches
per step raised the count from 365 to 389. The attention family saved
430.07 µs and total time fell by 421.88 µs. In the last 32 steps the
saving reached 554.18 µs for attention alone.

[Compute counters](../performance/history/granite-pr44/counters.csv.gz)
at decode step 64 with cache flushing show 256 blocks for the split
versus 16 for the old kernel. Sampled occupancy rose from 16.59% to
59.62% and DRAM throughput from 4.97% to 23.34% of peak. The separate
16-block merge reached 4.16% occupancy. The prompt attention family took
1120.93 µs versus 1119.01 µs previously.

### Prediction at index 78

The prompt prediction is index 0. PR #44 differed from PR #37 at one of
129 predictions, from the CPU at indices 11 and 78, and from native
llama.cpp at 78 and 110. Inputs stayed fixed throughout. The Systems
trace reproduced all PR #44 predictions.

A separate instrumented build recaptured the graph before consuming
input 205, keeping the KV history. Switching only the current attention
kernel left both leading logits unchanged for each history.

| Earlier decode attention | Current attention | Token 203 | Token 31 | Winner |
| --- | --- | ---: | ---: | ---: |
| Original | Original or split | 147.79153 | 147.22403 | 203 |
| Split | Original or split | 146.92853 | 147.04898 | 31 |

With zero-based indices, the first differing KV row was input 150 in
layer 4. At layer 3, attention output 70 changed from 0.14759336 to
0.14759335. Dividing by the Q8_1 block scale gave 67.5 versus 67.49999,
so rounding produced 68 versus 67. This was the only differing code in
that layer's 1024-element attention output. Restoring just that code in
a diagnostic replay flipped the prediction back to 203 (147.73094 versus
147.33113) and recovered all 129 PR #37 winners. KV values still differed.
The measured engine uses normal quantization throughout. This test
establishes sensitivity to rounding on one sequence. It does not measure
quality during free generation.

The [metadata](../performance/history/granite-pr44/metadata.json) records
checksums. Raw Nsight reports and the separate diagnostic script, KV
snapshots and scores are archived on black under
`~/.local/share/tensor-engine/profiles/granite-pr20-1a82e1c/`.

## PR #45 decode routing

[PR #45 at be7db8b](../performance/history/granite-after-router.json.gz)
ran on black with the same GPU, driver, model, tokens and 6144 MiB
budget as [PR #44](../performance/history/granite-after-split.json.gz).
The table uses medians of five passes after one warmup with 128 prompt
and 128 decode tokens. Both comparison rows use saved data. Native
llama.cpp used CUDA with flash attention disabled and F32 KV.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| PR #44 | 15717.63 | 646.01 |
| PR #45 | 15662.25 | 745.51 |
| llama.cpp native Q8_0 | 18490.71 | 615.64 |

Decode improved by 15.4% over PR #44 and exceeded the saved llama.cpp
rate by 21.1%. Decode p95 fell from 1.55 to 1.35 ms. Prefill changed
by −0.35% versus PR #44 and remained 15.3% behind llama.cpp. The prompt
still uses the original router. Each pass captured one graph and replayed
it 128 times, with 1,420,500,160 bytes of resident weights.

### Choosing the reduction order

Keeping the original eight interleaved FMA chains yielded 706.73 decode
tok/s. Splitting the inner dimension across 32 blocks reduced the length
of each chain. The new kernel reuses the previous attention output for
partial sums. A second kernel reduces the partials, ranks experts with
warp votes and normalizes the selected scores. The reduction can change
F32 rounding. CUDA tests cover ties, NaNs, partial warps and widths that
leave an incomplete tile. They compare the selected IDs and allow an
absolute difference of 0.000002 in the normalized weights on those cases.

On the fixed replay, predictions changed at indices 11 and 78 versus PR #44
and at 11 and 110 versus native llama.cpp. All 129 predictions agreed
with the saved CPU run. These comparisons describe one input sequence
and do not establish a quality ranking.

### Nsight comparison with PR #44

The [Systems timeline](../performance/history/granite-pr45/timeline.csv.gz)
covers all 128 decode steps, including graph capture. Values are mean
microseconds per step except for the launch count.

| Component | PR #44 | PR #45 |
| --- | ---: | ---: |
| Router product or partial products | 236.17 | 45.01 |
| Selection and weights, including final reduction in PR #45 | 61.65 | 40.29 |
| Router family total | 297.82 | 85.30 |
| Expert products and preparation | 592.96 | 592.88 |
| Attention including KV and RoPE | 166.54 | 167.33 |
| Time covered by kernels | 1563.38 | 1352.30 |
| Total marked time | 1745.00 | 1527.36 |
| Kernel launches per step | 389 | 365 |

Routing fell by 71.4%, accounting for 212.52 µs of the 217.65 µs
reduction in marked time. Combining selection and normalization saved
one launch per layer. Prompt routing took 349.70 µs versus 348.93 µs.

[Compute counters](../performance/history/granite-pr45/counters.csv.gz)
at decode step 64 with cache flushing show the product spreading from
one block to 32. Sampled occupancy stayed close to 16%, while DRAM
throughput increased from 1.87% to 8.03% of peak. The fused selection
kernel reached 60.48% occupancy. These are individual launch samples.
Use the uninstrumented results above for throughput.

Compare the saved profiles from the repository root with

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/nsight/report.py "$history/granite-pr45" \
    --baseline "$history/granite-pr44" --counters all
```

For a fresh engine-only replay, follow the PR #38 setup and set
`BASELINE` to the absolute PR #44 profile directory before running
`ENGINE_ONLY=1 bash "$scripts/replay.sh"` in a fresh directory.
[Metadata](../performance/history/granite-pr45/metadata.json) includes
checksums for the exports and raw reports archived on black in
`~/.local/share/tensor-engine/profiles/granite-pr21-be7db8b/`.

## PR #46 prefill expert GEMM

[PR #46 at 3d75138](../performance/history/granite-after-expert-pair.json.gz)
ran on black with the RTX 4070 Ti SUPER, a 6144 MiB budget, Granite 3.1
1B A400M, Q8_0 weights, Q8_1 activations and F32 KV. Rates are medians
of five passes after one warmup on 128 prompt and 128 decode tokens.
[PR #45](../performance/history/granite-after-router.json.gz) and native
llama.cpp CUDA (flash attention disabled) use saved measurements.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| PR #45 | 15662.25 | 745.51 |
| PR #46 | 18257.39 | 746.48 |
| llama.cpp native Q8_0 | 18490.71 | 615.64 |

Prefill improved by 16.6% over PR #45 and finished 1.26% behind the saved
llama.cpp run. First-token latency fell from 8.17 to 7.01 ms. Decode
changed by +0.13% versus PR #45 and remained 21.3% above llama.cpp.
Each pass captured one graph and launched it 128 times. All 129
predictions matched PR #45 and the CPU on the fixed sequence.

### Scheduling expert products

Each warp now computes 16 rows by 64 columns, doubling the number of
output columns that reuse each activation fragment. Blocks for gate
and up alternate in one grid and still write separate results for
SwiGLU packing. A constant inner dimension lets the compiler optimize
the 1024-wide product. Other widths retain the dynamic loop. On this
workload, specializing the 512-wide down product as well reduced throughput
in exploratory runs, so only the 1024-wide specialization ships.

The last layer only needs the final prompt row for its FFN. All rows
still update KV. This removes one full grouped expert batch and leaves
one vector gate/up and one vector down operation. Tests compare both
banks and the down product against integer dot products across tile and
route chunk boundaries, including widths 64, 128, 512 and 1024.

### Nsight comparison with PR #45

The [Systems trace](../performance/history/granite-pr46/timeline.csv.gz)
covers one instrumented pass. Times are microseconds per 128-token prompt.

| Component | PR #45 | PR #46 |
| --- | ---: | ---: |
| Gate and up, including final vector product | 3328.01 | 2421.80 |
| Down, including final vector product | 1120.86 | 979.91 |
| Expert family including route preparation and packing | 4624.88 | 3570.73 |
| Time covered by kernels | 7364.91 | 6189.84 |
| Time outside kernels | 1253.13 | 1700.31 |
| Total marked time | 8618.04 | 7890.14 |
| Kernel launches per prompt | 461 | 435 |

The expert family saved 1054.15 µs (22.8%). Gate and up went from 48
matrix launches to 23 paired launches and a final vector launch. The
paired grids alone took 2406.12 µs. These totals include the benefit of
skipping earlier rows in the final FFN.

[Compute samples](../performance/history/granite-pr46/counters.csv.gz)
with cache flushing show tensor pipe activity rising from 6.98% for one
gate or up product to 8.33% for the pair. DRAM throughput rose from 43.96%
to 57.63% of peak despite occupancy falling from 31.84% to 13.11%.
One paired launch computes twice the projections of one previous launch.

Decode retained 365 launches per token. Kernel coverage changed from
1352.30 to 1350.19 µs, while time outside kernels rose from 175.06 to
405.02 µs. Marked decode time therefore rose from 1527.36 to 1755.20 µs.
The extra time outside kernels persisted beyond the first graph capture.
Its cause is unresolved. The five uninstrumented passes above show no
corresponding throughput loss.

Compare the saved profiles from the repository root with

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/nsight/report.py "$history/granite-pr46" \
    --baseline "$history/granite-pr45" --counters all
```

[Metadata](../performance/history/granite-pr46/metadata.json) includes
checksums for the exported data and raw reports archived on black in
`~/.local/share/tensor-engine/profiles/granite-pr22-3d75138/`.

## PR #47 prefill attention

[PR #47 at 6f2b13b](../performance/history/granite-after-prefill-attention.json.gz)
ran on black with the RTX 4070 Ti SUPER, Granite 3.1 1B A400M, Q8_0
weights, Q8_1 activations, F32 KV and 6144 MiB. Rates are medians of
five uninstrumented passes after one warmup on the same 128 prompt and
128 decode tokens. Both [PR #46](../performance/history/granite-after-expert-pair.json.gz)
and native llama.cpp CUDA use saved data. The llama.cpp run used F32
KV and disabled flash attention.

| Implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| PR #46 | 18257.39 | 746.48 |
| PR #47 | 20325.03 | 746.39 |
| llama.cpp native Q8_0 | 18490.71 | 615.64 |

Prefill gained 11.3% over PR #46. First-token latency fell from 7.01 to
6.30 ms. Decode changed by −0.01% with p95 at 1.34 ms. Relative to the
saved llama.cpp configuration, prefill was 9.9% faster and decode was
21.2% faster. These numbers apply to this workload and attention setting.

Four consecutive queries for one head share each key and value load.
A 128-thread block handles four rows and applies online softmax in
64-key tiles. The kernel keeps F32 KV and accumulators and uses no
additional global scratch. Single-token decode keeps its existing path.

### Numerical checks

Top-1 changed at indices 78 and 110 versus PR #46 and at 11 and 78 versus
native llama.cpp. Index 0 is the prompt prediction. Replaying fixed
tokens keeps later inputs independent of those predictions. The new
kernel changes the order of F32 reductions. These comparisons do not
measure free-generation quality.

The CUDA reference test covers partial query groups, cached prefixes,
causal masking with NaNs in future values and the original fallback.
Finite results agreed with the reference within an absolute tolerance
of 0.00001. Compute Sanitizer memcheck and racecheck reported no errors
or hazards for that test.

### Nsight comparison with PR #46

The [Systems trace](../performance/history/granite-pr47/timeline.csv.gz)
covers one instrumented pass. Times below are microseconds per prompt.

| Component | PR #46 | PR #47 |
| --- | ---: | ---: |
| Causal attention kernel | 1064.13 | 378.56 |
| Attention including rotary table and KV append | 1117.31 | 432.06 |
| Expert family | 3570.73 | 3553.38 |
| Time covered by kernels | 6189.84 | 5484.71 |
| Time outside kernels | 1700.31 | 1158.86 |
| Total marked time | 7890.14 | 6643.57 |

Attention including RoPE and KV saved 685.25 µs (61.3%), accounting
for most of the 705.12 µs reduction in kernel coverage. The prompt still
launched 435 kernels. Decode kernel coverage stayed nearly constant at
1349.81 versus 1350.19 µs per token. Time outside decode kernels fell
from 405.02 to 167.22 µs. The previous trace also showed substantial
variation outside kernels. Use the uninstrumented rates for throughput.

The first prompt attention launch in the cache-flushed [Compute samples](../performance/history/granite-pr47/counters.csv.gz)
used 512 blocks of 128 threads versus 2048 blocks of 256 threads.
Sampled duration fell from 47.36 to 17.95 µs while occupancy declined
from 88.67% to 42.83%. The measured DRAM reads were similar at roughly
1.1 MB per launch. Reuse occurs within the block and does not imply a
fourfold reduction in physical DRAM traffic.

Compare the profiles from the repository root with

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/nsight/report.py "$history/granite-pr47" \
    --baseline "$history/granite-pr46" --counters all
```

[Metadata](../performance/history/granite-pr47/metadata.json) includes
checksums for the exports and raw reports archived on black in
`~/.local/share/tensor-engine/profiles/granite-pr23-6f2b13b/`.

## PR #48 prompt length comparison

On black, Tensor Engine led prefill at 128 tokens and decode at all
five lengths. Native llama.cpp CUDA with Flash Attention led prefill
from 512 through 4096 tokens. At 4096, its prompt took 91.18 ms versus
273.03 ms for Tensor Engine. With Flash Attention off, llama.cpp took
293.22 ms. The relative ranking depends on prompt length and phase.

### Prefill throughput in tokens per second

| Prompt tokens | Tensor Engine | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: |
| 128 | 20325.03 | 18490.71 | 18792.73 |
| 512 | 28411.44 | 37736.87 | 46509.82 |
| 1024 | 26095.91 | 30896.55 | 56950.15 |
| 2048 | 20915.66 | 24369.32 | 54400.72 |
| 4096 | 15002.12 | 13969.28 | 44922.89 |

### Decode throughput in tokens per second

| Prompt tokens | Tensor Engine | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: |
| 128 | 746.39 | 615.64 | 596.42 |
| 512 | 680.22 | 556.15 | 529.25 |
| 1024 | 618.15 | 518.09 | 477.64 |
| 2048 | 528.84 | 454.99 | 402.26 |
| 4096 | 411.22 | 363.97 | 303.51 |

### Conditions and reuse

The [saved sweep](../performance/history/granite-pr48.json.gz) includes
per-step nanoseconds, predictions and input IDs. Each cell reports
the median rate over five passes after one warmup. Each pass clears KV,
processes the full prompt in one batch and replays 128 single-token
inputs. The fixed sequence cycles through the 640 IDs in `tokens.txt`
to supply up to 4224 IDs. Repetition can affect expert routing. The
results describe this sequence and do not establish a ranking on
unrelated workloads.

- Black used an RTX 4070 Ti SUPER and driver 595.112.07. Both engines
  read Granite 3.1 1B A400M Instruct Q8_0 and used F32 KV.
- Tensor Engine at `6f2b13b` used Q8_1 activations and a 6144 MiB budget.
  Its 128 and 512 measurements were reused. Each pass captured one
  CUDA graph and launched it 128 times.
- llama.cpp at `d3178706c` offloaded all 25 layers. Its 128-token
  Flash Attention off result comes from the [PR #47 report](../performance/history/granite-after-prefill-attention.json.gz).
  The other nine runs checked the logged Flash Attention mode, graph
  operation, batch sizes, KV types and offload. All five enabled runs
  contained `FLASH_ATTN_EXT`.
- The three reused samples carry `reused_from`. The raw output and
  logs for the twelve new runs are archived on black under
  `~/.local/share/tensor-engine/profiles/granite-pr24/`.

### Reproduce the sweep

Display the saved tables without a GPU or run a new comparison with
the model and CUDA build paths from the PR #38 setup. Use a fresh output
file. Omit `--reuse-llama` to measure both llama.cpp configurations again.

```bash
saved=benchmarks/performance/history/granite-pr48.json.gz
python3 benchmarks/granite/prompt_sweep.py --show "$saved"
python3 benchmarks/granite/prompt_sweep.py --model "$M" --llama-build "$B" \
    --reuse-llama "$saved" --output /tmp/granite-lengths.json.gz
```

## PR #49 profiling 4096-token prefill

Attention accounts for **138.29 ms (78.5%)** of the 176.12 ms gap on
black. Expert execution contributes **33.26 ms (18.9%)**. Prioritize
a Tensor Core path for long causal attention, then improve expert tiling.

The [PR #48 sweep](../performance/history/granite-pr48.json.gz) measured
273.03 ms (15,002 tok/s) for Tensor Engine and 91.18 ms (44,923 tok/s)
for llama.cpp CUDA with Flash Attention. These are saved five-pass medians.
Use the separate Nsight Systems trace below for attribution. Instrumentation
and run variation change the gap from 181.85 to 176.12 ms.

### Where the time went

Each row gives milliseconds for one marked prefill on the same RTX 4070 Ti
SUPER and Granite Q8_0 input. Positive deltas favor llama.cpp. Kernel
intervals did not overlap. The last component includes host work, copies
and any other time outside GPU kernels.

| Component | Tensor Engine | llama.cpp FA | Delta |
| --- | ---: | ---: | ---: |
| Attention including RoPE and KV handling | 161.27 | 22.97 | +138.29 |
| Experts including packing and activation | 63.96 | 30.70 | +33.26 |
| Router and TopK | 3.13 | 0.65 | +2.48 |
| Dense projections | 17.75 | 5.47 | +12.28 |
| Normalization and other packing | 2.81 | 2.36 | +0.45 |
| Other kernels including reduction and residual | 7.95 | 8.60 | −0.64 |
| Outside kernels | 15.30 | 25.31 | −10.00 |
| **NVTX wall time** | **272.17** | **96.05** | **+176.12** |

The following subsets explain the first two rows. The final layer attends
to the full sequence but runs its experts for the last token only.

| Kernel subset | Tensor Engine ms | llama.cpp FA ms | Delta ms | Time ratio |
| --- | ---: | ---: | ---: | ---: |
| Attention core, 24 layers including FA mask and fixup | 160.59 | 18.48 | 142.12 | 8.69× |
| Gate and up, 23 layers | 38.45 | 14.90 | 23.56 | 2.58× |
| Down, 23 layers | 19.35 | 8.37 | 10.98 | 2.31× |
| **Expert GEMM total** | **57.80** | **23.27** | **34.53** | **2.48×** |

### What the counters show

Nsight Compute sampled the first launch per configuration within prefill.
The table uses cache flushing. Tensor activity is the percentage of peak
sustained active cycles, DRAM is throughput relative to peak elapsed,
and long scoreboard is warp cycles waiting on L1TEX dependencies per
active issue. These samples diagnose the kernels. All cumulative times
above come from Systems.

| Operation | Backend | Tensor activity % | DRAM % | L2 hit % | Long scoreboard |
| --- | --- | ---: | ---: | ---: | ---: |
| Attention | Engine | 0.00 | 0.88 | 99.78 | 4.75 |
| Attention | llama.cpp | 47.99 | 11.26 | 95.53 | 0.60 |
| Gate and up | Engine | 14.37 | 16.19 | 98.72 | 5.22 |
| Gate and up | llama.cpp | 31.70 | 60.26 | 73.58 | 0.80 |
| Down | Engine | 14.27 | 27.96 | 97.27 | 3.46 |
| Down | llama.cpp | 28.72 | 67.19 | 89.89 | 0.98 |

**Attention.** Both caches store F32. Tensor Engine's
`prefill_attention` shares a 64-key tile across four queries per block.
It computes F32 dot products, warp reductions and online softmax with
block barriers on each tile. The causal scan grows quadratically with
length. High L2 reuse and low DRAM throughput point away from external
bandwidth saturation. llama.cpp spends 1.52 ms converting K/V to F16
and 17.54 ms in `flash_attn_ext_f16` using Tensor Cores. Mask bounds
and stream-K fixup add 0.74 and 0.19 ms. Tensor Engine rotates Q inside
attention, so the inclusive comparison accounts for separately launched
RoPE and cache operations.

**Experts.** Both paths use quantized Tensor Core products. Tensor
Engine schedules one warp per block for a 16 × 64 output tile, with
65,536 blocks per projection launch including partially filled or skipped
tiles. The paired kernel writes separate gate and up buffers.
llama.cpp uses eight warps per block, a 128-column MMQ specialization
and fused gate/up/GLU writeback. Its grids are 288 × 8 and 2304 × 1.
The lower Tensor Core activity and longer load dependencies in both
Engine projections also occur on down, where GLU fusion cannot explain
the difference. Test larger cooperative tiles and staged loads before
attributing the gap to fusion alone. The trace cannot isolate each
change's contribution.

The inclusive expert row adds Engine's `swiglu_q81` (6.00 ms), route
packing and the last-token path. llama.cpp spends 2.98 ms preparing IDs
and 4.42 ms quantizing grouped inputs. We attribute packing by the
following GEMM to avoid counting dense projections. With cache flushing
disabled the Tensor activity ranking persists (attention 0 vs 47.53%,
gate/up 13.90 vs 30.53%, down 13.85 vs 26.71%).

### Inspect or repeat the capture

The [metadata](../performance/history/granite-pr49/metadata.json) records
the raw archive on black and its SHA-256. It contains two Systems and
four Compute reports. The [timeline](../performance/history/granite-pr49/timeline.csv.gz)
and [counters](../performance/history/granite-pr49/counters.csv.gz)
cover only prefill. Each backend matched its own PR #48 top-1 predictions
for all 129 positions. The repeated input may affect routing.

Read the saved profile locally in microseconds. Use `--counters none`
for the second replay policy.

```bash
python3 benchmarks/granite/nsight/report.py benchmarks/performance/history/granite-pr49 --counters all
```

To recapture, set M and B as in PR #38 and run from a fresh directory.
The default long replay pins the PR #48 merge. For a later Engine revision
set REVISION and ENGINE_ONLY=1 to compare with this saved profile.
Grid classification assumes this model and llama.cpp revision.

```bash
script="$PWD/benchmarks/granite/nsight/replay.sh"
cd "$(mktemp -d)"
LONG_PREFILL=1 M="$M" B="$B" bash "$script"
```

## PR #50 Tensor Core prefill attention

At 4096 tokens, prefill improved **2.22×** to 33,316 tok/s. End-to-end
time fell from 273.03 to 122.94 ms. llama.cpp with Flash Attention
still leads at 91.18 ms. The largest remaining cost is expert GEMM.

Black ran only Tensor Engine at `24812a3` on the same RTX 4070 Ti SUPER
with Granite Q8_0, Q8_1 activations, F32 KV and a 6144 MiB budget.
The [new sweep](../performance/history/granite-pr50.json.gz) reuses both
llama.cpp CUDA configurations from the
[PR #48 sweep](../performance/history/granite-pr48.json.gz).
All rates are medians after one warmup and five timed passes.
Each pass uses the same fixed tokens and 128 decode steps.

### Prefill throughput in tokens per second

| Prompt | PR #48 | PR #50 | Change | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 20,325.03 | 21,119.33 | +3.91% | 18,490.71 | 18,792.73 |
| 512 | 28,411.44 | 33,198.43 | +16.85% | 37,736.87 | 46,509.82 |
| 1024 | 26,095.91 | 34,415.56 | +31.88% | 30,896.55 | 56,950.15 |
| 2048 | 20,915.66 | 34,104.13 | +63.06% | 24,369.32 | 54,400.72 |
| 4096 | 15,002.12 | 33,316.47 | +122.08% | 13,969.28 | 44,922.89 |

### Decode throughput in tokens per second

| Prompt | PR #48 | PR #50 | Change | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 746.39 | 746.55 | +0.02% | 615.64 | 596.42 |
| 512 | 680.22 | 680.60 | +0.06% | 556.15 | 529.25 |
| 1024 | 618.15 | 618.73 | +0.09% | 518.09 | 477.64 |
| 2048 | 528.84 | 529.81 | +0.18% | 454.99 | 402.26 |
| 4096 | 411.22 | 411.75 | +0.13% | 363.97 | 303.51 |

Decode uses the same kernels. Changes below 0.2% are too small to
claim a speedup. With half operands and F32 accumulation, top-1 matched
PR #48 at 127 of 129 positions for each of 128 and 512, and all 129
positions at each longer length. The fixed sequence isolates timing
from generated token choices. These counts do not measure model quality.

### Nsight comparison with PR #49

The [4096-token timeline](../performance/history/granite-pr50/timeline.csv.gz)
covers one NVTX prefill. Both reference columns use saved PR #49 traces.
Times are milliseconds. The two indented subsets are included in their
parent rows.

| Operation | PR #49 | PR #50 | llama.cpp FA on |
| --- | ---: | ---: | ---: |
| Attention with RoPE and KV handling | 161.27 | 14.76 | 22.97 |
| ↳ Attention core including FA mask and fixup | 160.59 | 14.10 | 18.48 |
| Experts with packing and activation | 63.96 | 62.47 | 30.70 |
| ↳ Expert GEMM | 57.80 | 56.34 | 23.27 |
| Dense projections | 17.75 | 17.25 | 5.47 |
| Wall time | 272.17 | 123.50 | 96.05 |

Attention saved 146.51 of the 148.67 ms traced improvement. The 24
launches now use 1024 blocks each, down from 16,384. Four warps reuse
32-key tiles across 64 queries. Both matrix products run on Tensor Cores
without writing the score matrix to global memory. The full trace still
contains 435 launches. Expert GEMM alone takes 33.07 ms longer than
llama.cpp, partly offset by lower attention and outside-kernel times.

[Compute counters](../performance/history/granite-pr50/counters.csv.gz)
for the first attention launch with cache flushing show Tensor activity
rising from 0 to 34.63% and long scoreboard stalls dropping from 4.75
to 2.01 cycles per active issue. DRAM throughput rises from 0.88% to
9.24% of peak. Without flushing, Tensor activity is 34.68%.
The [metadata](../performance/history/granite-pr50/metadata.json) locates
the archived raw reports and checksum on black.

Read both captures locally with the commands below. For a fresh capture
use the PR #49 replay procedure with LONG_PREFILL=1 and ENGINE_ONLY=1.
For a fresh sweep use the PR #48 procedure with --reuse-llama.

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/prompt_sweep.py --show "$history/granite-pr50.json.gz"
python3 benchmarks/granite/nsight/report.py "$history/granite-pr50" \
    --baseline "$history/granite-pr49" --counters all
```

## PR #51 multi-warp expert GEMM

At 4096 tokens, Tensor Engine reached **44,178 tok/s** in prefill,
up 32.60% over PR #50 and 1.66% below llama.cpp CUDA with Flash Attention.
The largest remaining relative throughput gaps are at 1024 and 2048
tokens. Decode changed by at most 0.10%.

Black ran Tensor Engine at `dde8696` on the same RTX 4070 Ti SUPER,
Granite Q8_0 weights, Q8_1 activations, F32 KV and 6144 MiB budget.
The [PR #51 sweep](../performance/history/granite-pr51.json.gz) reuses
both llama.cpp controls from [PR #50](../performance/history/granite-pr50.json.gz).
Each rate is the median of five passes after one warmup with 128 fixed
decode inputs. All 645 top-1 predictions matched PR #50. The final
column compares PR #51 throughput with Flash Attention enabled in llama.cpp.

### Prefill throughput in tokens per second

| Prompt | PR #50 | PR #51 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 21,119.33 | 24,404.22 | +15.55% | 18,490.71 | 18,792.73 | +29.86% |
| 512 | 33,198.43 | 44,701.26 | +34.65% | 37,736.87 | 46,509.82 | -3.89% |
| 1024 | 34,415.56 | 48,611.07 | +41.25% | 30,896.55 | 56,950.15 | -14.64% |
| 2048 | 34,104.13 | 46,521.80 | +36.41% | 24,369.32 | 54,400.72 | -14.48% |
| 4096 | 33,316.47 | 44,177.79 | +32.60% | 13,969.28 | 44,922.89 | -1.66% |

### Decode throughput in tokens per second

| Prompt | PR #50 | PR #51 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 746.55 | 746.70 | +0.02% | 615.64 | 596.42 | +25.20% |
| 512 | 680.60 | 680.18 | -0.06% | 556.15 | 529.25 | +28.52% |
| 1024 | 618.73 | 619.32 | +0.10% | 518.09 | 477.64 | +29.66% |
| 2048 | 529.81 | 530.10 | +0.05% | 454.99 | 402.26 | +31.78% |
| 4096 | 411.75 | 411.68 | -0.02% | 363.97 | 303.51 | +35.64% |

### Nsight comparison with PR #50

The [Systems timeline](../performance/history/granite-pr51/timeline.csv.gz)
covers one 4096-token prefill. The first three rows are components
of expert time. The total also includes the last layer's single-token
expert path. Grouped projections run in the preceding 23 layers.

| Component | PR #50 ms | PR #51 ms | Saved ms |
| --- | ---: | ---: | ---: |
| Gate, up, SwiGLU and Q8_1 packing | 43.43 | 20.29 | 23.14 |
| Down | 18.89 | 11.70 | 7.19 |
| Route preparation | 0.11 | 0.24 | −0.13 |
| **Expert total** | **62.47** | **32.27** | **30.21** |
| Attention | 14.76 | 14.68 | 0.08 |
| Dense projections | 17.25 | 16.61 | 0.64 |
| **Prefill wall time** | **123.50** | **92.19** | **31.32** |

Experts account for 96.5% of the traced reduction. PR #50 spent 37.45 ms
in the paired projection and 5.99 ms in a separate packing kernel. PR #51
writes Q8_1 blocks directly. The report's GEMM subtotal includes packing
only in PR #51, so use the first row above to compare equivalent work.
Fusion removed 23 launches, reducing the total from 435 to 412. Larger
route chunks reduce the number of partially filled tiles at expert
boundaries. Route preparation itself costs an extra 0.13 ms.

[Compute counters](../performance/history/granite-pr51/counters.csv.gz)
sample the first launch per configuration. With cache flushing, active
warps rose from 14.04% to 32.46% of peak for gate/up and from 13.67%
to 32.71% for down. Tensor activity rose from 14.44% to 21.70% and
14.28% to 19.07% respectively. Without flushing, the new values were
21.67% and 18.51%. For the sampled gate/up and packing kernels combined,
DRAM writes fell from 138.57 to 11.75 MB with flushing. Down still
shows load stalls. Long scoreboard cycles per active issue increased
from 3.48 to 3.89 while DRAM throughput rose from 27.88% to 55.60%
of peak. These counters describe individual launches.

The saved PR #49 llama.cpp FA trace shows 30.70 ms for experts and
5.47 ms for dense projections. Dense projections now have the larger
gap at 4096. Separate runs under instrumentation can change the total
ranking. Use the sweep medians for end-to-end comparisons.

### Inspect and reproduce

The [metadata](../performance/history/granite-pr51/metadata.json) records
the archive on black and its SHA-256. Inspect the portable exports locally.

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/prompt_sweep.py --show "$history/granite-pr51.json.gz"
python3 benchmarks/granite/nsight/report.py "$history/granite-pr51" \
    --baseline "$history/granite-pr50" --counters all
```

To repeat on a CUDA host with M and B set as in PR #38, check out the
measured revision and use a fresh output directory.

```bash
repo=$PWD
history="$repo/benchmarks/performance/history"
scratch=$(mktemp -d)
python3 -B benchmarks/granite/prompt_sweep.py --model "$M" --llama-build "$B" \
    --reuse-llama "$history/granite-pr50.json.gz" --output "$scratch/sweep.json.gz"
cd "$scratch"
LONG_PREFILL=1 ENGINE_ONLY=1 BASELINE="$history/granite-pr50" M="$M" B="$B" \
    bash "$repo/benchmarks/granite/nsight/replay.sh"
```

## PR #52 multi-warp dense GEMM

At 4096 tokens, Tensor Engine reached **50,146 tok/s** in prefill,
13.51% above PR #51 and 11.63% above llama.cpp CUDA with Flash Attention.
The 1024-token runs overlap (57,005–57,248 vs 56,706–57,388 tok/s).
At 2048 the median still trails by 1.63%.

Black measured Tensor Engine at `5c5c686` on the same RTX 4070 Ti SUPER
with Granite Q8_0 weights, Q8_1 activations, F32 KV and 6144 MiB budget.
The [PR #52 sweep](../performance/history/granite-pr52.json.gz) reuses
both llama.cpp modes from [PR #51](../performance/history/granite-pr51.json.gz).
Each entry is the median of five passes after one warmup, with the same
prompt and 128 fixed decode inputs. All 645 top-1 predictions matched
PR #51. The final column compares PR #52 throughput with llama.cpp FA on.

### Prefill throughput in tokens per second

| Prompt | PR #51 | PR #52 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 24,404.22 | 26,119.38 | +7.03% | 18,490.71 | 18,792.73 | +38.99% |
| 512 | 44,701.26 | 51,383.51 | +14.95% | 37,736.87 | 46,509.82 | +10.48% |
| 1024 | 48,611.07 | 57,140.32 | +17.55% | 30,896.55 | 56,950.15 | +0.33% |
| 2048 | 46,521.80 | 53,516.10 | +15.03% | 24,369.32 | 54,400.72 | -1.63% |
| 4096 | 44,177.79 | 50,145.88 | +13.51% | 13,969.28 | 44,922.89 | +11.63% |

### Decode throughput in tokens per second

| Prompt | PR #51 | PR #52 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 746.70 | 746.72 | +0.00% | 615.64 | 596.42 | +25.20% |
| 512 | 680.18 | 680.12 | -0.01% | 556.15 | 529.25 | +28.51% |
| 1024 | 619.32 | 619.33 | +0.00% | 518.09 | 477.64 | +29.66% |
| 2048 | 530.10 | 529.79 | -0.06% | 454.99 | 402.26 | +31.70% |
| 4096 | 411.68 | 410.68 | -0.24% | 363.97 | 303.51 | +35.31% |

The single-token kernels are unchanged. Decode stayed within 0.25%
of PR #51 and above both llama.cpp configurations at every length.

### Nsight comparison with PR #51

The [Systems timeline](../performance/history/granite-pr52/timeline.csv.gz)
covers one 4096-token prefill. Each of 24 layers runs four projections.
The dense subtotal includes the final vocabulary vector product.

| Component | PR #51 ms | PR #52 ms | Saved ms |
| --- | ---: | ---: | ---: |
| Q and output, 48 launches | 10.884 | 3.853 | 7.031 |
| K and V, 48 launches | 5.608 | 1.822 | 3.786 |
| **Dense subtotal** | **16.610** | **5.793** | **10.817** |
| Experts | 32.265 | 32.727 | −0.462 |
| Attention | 14.679 | 14.830 | −0.151 |
| **Prefill wall time** | **92.186** | **82.212** | **9.973** |

All 412 launches remain. The new eight-warp blocks share 128-code
stages of Q8 inputs and weights. The 64 × 128 tile uses 27 KiB per
block at this length. The dense time is now close to the saved PR #49
llama.cpp FA trace (5.47 ms). Use the uninstrumented sweep medians
for overall comparisons.

### Warp stalls and occupancy

[Compute counters](../performance/history/granite-pr52/counters.csv.gz)
sample the first launch of each configuration with cache flushing.
Stall columns give warp cycles per issued instruction. Tensor activity
and active warp occupancy use separate peak denominators.

| Kernel | Occupancy % | Tensor activity % | Long scoreboard | Barrier | Wait | MIO throttle | Short scoreboard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PR #51 Q/output | 56.19 | 10.21 | 22.26 | 0.00 | 0.70 | 0.01 | 0.02 |
| PR #52 Q/output | 31.62 | 32.53 | 2.22 | 0.89 | 0.50 | 0.59 | 0.05 |
| PR #51 K/V | 54.24 | 10.15 | 21.50 | 0.00 | 0.69 | 0.01 | 0.02 |
| PR #52 K/V | 31.43 | 31.19 | 2.36 | 0.89 | 0.49 | 0.57 | 0.05 |
| PR #52 expert gate/up/GLU | 32.45 | 21.70 | 1.46 | 1.06 | 1.21 | 0.99 | 0.89 |
| PR #52 expert down | 32.71 | 19.08 | 3.87 | 1.95 | 1.85 | 0.85 | 0.57 |

The largest stall category on all four PR #52 products is
`long_scoreboard`. It indicates outstanding L1TEX dependencies.
`barrier` counts synchronization waits and `wait` covers fixed-latency
execution dependencies. Dense tensor activity increased despite lower
occupancy. None of these percentages directly measures recoverable time.

Dense, gate/up and down use 127, 95 and 82 registers per thread.
Their register limits allow two blocks per SM and the samples show
zero local or shared spill requests. Both expert grids span 38.79 waves
per SM. This aggregate does not establish how much time is lost to
uneven routing. Down is a candidate for an SM80+ asynchronous staging
experiment with a retained SM75 path. Its long scoreboard value is
also highest with cache flushing disabled (4.21). Compare elapsed
time and occupancy before expanding buffering to other projections.
The current integer products already rescale at each 32-code boundary
because each group has its own pair of input and weight scales.

### Inspect and reproduce

The [metadata](../performance/history/granite-pr52/metadata.json) records
the raw report archive on black and its checksum. Inspect both saved
profiles locally. Use `--counters none` to inspect the other cache policy.

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/prompt_sweep.py --show "$history/granite-pr52.json.gz"
python3 benchmarks/granite/nsight/report.py "$history/granite-pr52" \
    --baseline "$history/granite-pr51" --counters all
```

To repeat on black, use the PR #51 procedure at the PR #52 revision
with `--reuse-llama "$history/granite-pr51.json.gz"` and
`BASELINE="$history/granite-pr51"`.

## PR #53 asynchronous expert GEMM

At 2048 tokens, prefill rose from **53,516 to 55,394 tok/s**. The gap
to llama.cpp CUDA with Flash Attention changed from −1.63% to +1.83%.
At 4096 tokens, prefill reached **51,947 tok/s**, up 3.59% over PR #52.
All 645 fixed-input top-1 predictions matched PR #52. Decode decreased
by 0.09–0.21%, within the ±0.25% target.

Black measured Tensor Engine at `3fdd195` on the RTX 4070 Ti SUPER
with Granite Q8_0, Q8_1 activations, F32 KV and a 6144 MiB budget.
The [PR #53 sweep](../performance/history/granite-pr53.json.gz) reuses
both llama.cpp controls from [PR #52](../performance/history/granite-pr52.json.gz).
Each rate is the median of five passes after one warmup. Each pass
includes 128 fixed decode inputs. The last column compares PR #53
with llama.cpp FA on. These results apply to this repeated token fixture.

### Prefill throughput in tokens per second

| Prompt | PR #52 | PR #53 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 26,119.38 | 25,843.90 | -1.05% | 18,490.71 | 18,792.73 | +37.52% |
| 512 | 51,383.51 | 51,113.79 | -0.52% | 37,736.87 | 46,509.82 | +9.90% |
| 1024 | 57,140.32 | 58,467.88 | +2.32% | 30,896.55 | 56,950.15 | +2.67% |
| 2048 | 53,516.10 | 55,393.97 | +3.51% | 24,369.32 | 54,400.72 | +1.83% |
| 4096 | 50,145.88 | 51,947.42 | +3.59% | 13,969.28 | 44,922.89 | +15.64% |

### Decode throughput in tokens per second

| Prompt | PR #52 | PR #53 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 746.72 | 745.14 | -0.21% | 615.64 | 596.42 | +24.93% |
| 512 | 680.12 | 679.50 | -0.09% | 556.15 | 529.25 | +28.39% |
| 1024 | 619.33 | 618.65 | -0.11% | 518.09 | 477.64 | +29.52% |
| 2048 | 529.79 | 529.10 | -0.13% | 454.99 | 402.26 | +31.53% |
| 4096 | 410.68 | 410.18 | -0.12% | 363.97 | 303.51 | +35.15% |

### Choosing the prefill path

The initial asynchronous version at `681c7f2` used L1 bypass for all
16-byte copies. It lost 20.74% at 128 and 5.86% at 512 against PR #52.
The final version uses synchronous staging through 4096 assignments
(512 tokens with eight selected experts) and permits L1 caching for
the fused gate/up kernel above that threshold. The two shorter prompts
still measured 1.05% and 0.52% below PR #52. Neither short run used
the asynchronous kernel. The experiment does not isolate the cause
of those smaller differences.

The larger prompts use double buffering on SM80 and newer GPUs.
Each block resolves route addresses once, then overlaps copies of
the next 64 codes and scales with the current tile's INT8 products.
The SM80 module also uses m16n8k32 instructions. The measured gains
include these changes together. The SM75 synchronous and SM80
asynchronous modules both passed the grouped reference test on SM89.
Physical SM75 hardware was unavailable.

### Nsight comparison with PR #52

The [Systems timeline](../performance/history/granite-pr53/timeline.csv.gz)
covers one 4096-token prefill, with 412 kernels in each run. The first
two rows span 23 grouped layers. Expert total includes route preparation
and the last layer's single-token products.

| Component | PR #52 ms | PR #53 ms | Saved ms |
| --- | ---: | ---: | ---: |
| Gate, up, SwiGLU and packing | 20.625 | 17.881 | 2.744 |
| Down | 11.824 | 11.148 | 0.676 |
| **Expert total** | **32.727** | **29.303** | **3.424** |
| Attention | 14.830 | 14.788 | 0.042 |
| Dense projections | 5.793 | 5.722 | 0.071 |
| **Prefill wall time** | **82.212** | **78.579** | **3.633** |

[Compute counters](../performance/history/granite-pr53/counters.csv.gz)
sample the first launch per configuration with cache flushing. Stalls
use warp cycles per issued instruction.

| Operation | Registers/thread | Blocks/SM limit | Occupancy % | Tensor activity % | L2 hit % | Long scoreboard | Barrier | MIO throttle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PR #52 Gate/Up | 95 | 2 | 32.45 | 21.70 | 96.41 | 1.46 | 1.06 | 0.99 |
| PR #53 Gate/Up | 79 | 3 | 47.44 | 25.46 | 96.96 | 0.25 | 1.64 | 2.99 |
| PR #52 Down | 82 | 2 | 32.71 | 19.08 | 90.27 | 3.87 | 1.95 | 0.85 |
| PR #53 Down | 80 | 3 | 48.37 | 20.55 | 92.81 | 3.21 | 2.76 | 5.39 |

The SM89 device provides 100 KiB of shared memory per SM and reserves
1 KiB per block. Both 15 KiB stages fit in a 30 KiB block. Register
and shared memory limits each permit three 256-thread blocks per SM.
The samples show zero local and shared spills. The largest measured
stall category moved to MIO throttle in both kernels. Without cache
flushing, the same category leads at 3.07 and 5.43 cycles respectively.
The counters alone cannot identify a specific bank conflict.

### Inspect and reproduce

The [metadata](../performance/history/granite-pr53/metadata.json) records
the raw archive on black and its checksum. Compare the portable exports
without a GPU.

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/prompt_sweep.py --show "$history/granite-pr53.json.gz"
python3 benchmarks/granite/nsight/report.py "$history/granite-pr53" \
    --baseline "$history/granite-pr52" --counters all
```

For a new capture use the PR #51 procedure at the PR #53 revision with
`--reuse-llama "$history/granite-pr52.json.gz"` and
`BASELINE="$history/granite-pr52"`.

## PR #54 shared memory in expert GEMM

At 4096 tokens, prefill reached **54,796 tok/s**, up 5.48% over PR #53
and 21.98% ahead of llama.cpp CUDA with Flash Attention. The largest
gain over PR #53 was 8.41% at 1024 tokens. All 645 fixed-input top-1
predictions matched PR #53.

Black measured [Tensor Engine at da5c43b](../performance/history/granite-pr54.json.gz)
on the RTX 4070 Ti SUPER with Granite Q8_0, Q8_1 activations, F32 KV
and a 6144 MiB budget. Rates are medians of five passes after one warmup
with 128 fixed decode inputs per pass. Both llama.cpp controls come
from the [PR #53 sweep](../performance/history/granite-pr53.json.gz).
The last column compares PR #54 with FA on.

### Prefill throughput in tokens per second

| Prompt | PR #53 | PR #54 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 25,843.90 | 26,076.25 | +0.90% | 18,490.71 | 18,792.73 | +38.76% |
| 512 | 51,113.79 | 51,338.75 | +0.44% | 37,736.87 | 46,509.82 | +10.38% |
| 1024 | 58,467.88 | 63,384.58 | +8.41% | 30,896.55 | 56,950.15 | +11.30% |
| 2048 | 55,393.97 | 58,496.33 | +5.60% | 24,369.32 | 54,400.72 | +7.53% |
| 4096 | 51,947.42 | 54,796.29 | +5.48% | 13,969.28 | 44,922.89 | +21.98% |

### Decode throughput in tokens per second

| Prompt | PR #53 | PR #54 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 745.14 | 747.26 | +0.28% | 615.64 | 596.42 | +25.29% |
| 512 | 679.50 | 680.26 | +0.11% | 556.15 | 529.25 | +28.53% |
| 1024 | 618.65 | 619.24 | +0.10% | 518.09 | 477.64 | +29.65% |
| 2048 | 529.10 | 529.71 | +0.11% | 454.99 | 402.26 | +31.68% |
| 4096 | 410.18 | 410.89 | +0.17% | 363.97 | 303.51 | +35.38% |

The first two prompts use synchronous staging. Decode uses separate
kernels. The small changes there cannot be attributed to the new
matrix loads. At 128 tokens decode was 0.28% faster, just outside the
±0.25% band. All other decode results were within that band.

### What caused MIO throttle?

PR #53 issued many scalar shared loads from three concurrent blocks
per SM. To separate the effect of concurrency from the access pattern,
a [microbenchmark](../performance/history/granite-pr54/ablation.csv)
used 32,768 synthetic routes across 32 experts with the same 8 × 160 × 4
grid. The second run reserved 8 KiB of unused dynamic shared memory
per block to limit PR #53 to two blocks per SM. The third separated
scales and permuted code addresses while keeping scalar code reads
and the old packing step. The final version added matrix loads, paired
scale reads, permuted packing and fewer barriers. Each pair below
lists Gate/Up first and Down second. Compute sampled one launch per
configuration with cache flushing and unlocked clocks.

| Variant | Shared load instructions (millions) | LDSM (millions) | MIO cycles per issue | Duration (µs) |
| --- | ---: | ---: | ---: | ---: |
| PR #53 | 32.73 / 16.10 | 0 / 0 | 3.15 / 5.33 | 782 / 468 |
| PR #53 limited to two blocks | 32.73 / 16.10 | 0 / 0 | 2.04 / 1.91 | 866 / 471 |
| New layout with scalar reads | 28.44 / 13.96 | 0 / 0 | 1.02 / 1.14 | 762 / 409 |
| PR #54 | 6.97 / 3.22 | 5.37 / 2.68 | 0.95 / 0.65 | 717 / 396 |

Lower concurrency alone reduced the stall metric but failed to save
time. The load wavefront count barely changed from PR #53 to PR #54
(16.31 to 16.13 million for Down). Ordinary Down load bank conflicts
fell from 200,347 to zero. These results point to shared instruction
issue pressure under concurrency as the main source of MIO stalls.
The layout reduced stalls even before introducing grouped loads.
The final experiment combines several changes, so it cannot isolate
the time saved by removing a single barrier.

### Nsight comparison with PR #53

The [Systems timeline](../performance/history/granite-pr54/timeline.csv.gz)
covers one 4096-token prefill with 412 launches, including 23 launches
of each grouped product. Its wall time includes profiling overhead.

| Component | PR #53 ms | PR #54 ms | Saved ms |
| --- | ---: | ---: | ---: |
| Gate, up, SwiGLU and packing | 17.881 | 16.631 | 1.251 |
| Down | 11.148 | 9.323 | 1.825 |
| Grouped products | 29.029 | 25.954 | 3.075 |
| Expert total | 29.303 | 26.231 | 3.072 |
| Prefill wall time | 78.579 | 76.059 | 2.520 |

[Compute counters](../performance/history/granite-pr54/counters.csv.gz)
cover the first launch per configuration with cache flushing.
Stalls are warp cycles per issued instruction.

| Operation | Registers/thread | Blocks/SM limit | Occupancy % | Tensor activity % | Long scoreboard | Barrier | MIO throttle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PR #53 Gate/Up | 79 | 3 | 47.44 | 25.46 | 0.25 | 1.64 | 2.99 |
| PR #54 Gate/Up | 100 | 2 | 31.09 | 27.28 | 0.35 | 0.80 | 0.90 |
| PR #53 Down | 80 | 3 | 48.37 | 20.55 | 3.21 | 2.76 | 5.39 |
| PR #54 Down | 112 | 2 | 32.37 | 25.07 | 4.00 | 2.13 | 0.63 |

Both products use 26 KiB per block and show zero spills. Without
cache flushing, MIO throttle fell from 3.07 to 0.91 and 5.43 to 0.64.
Ordinary shared loads and stores recorded zero bank conflicts in both
cache modes. Asynchronous copies still recorded 12.39 million and
2.59 million conflicts with cache flushing. Down now spends the most
stall cycles on long scoreboard waits. Its L2 hit rate fell from
92.81% to 88.18%.

### Inspect and reproduce

The [metadata](../performance/history/granite-pr54/metadata.json)
records the checksum and path on black for the raw profiles, sweep,
microbenchmark sources and counters. To compare the portable exports,
run the following commands.

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/prompt_sweep.py --show "$history/granite-pr54.json.gz"
python3 benchmarks/granite/nsight/report.py "$history/granite-pr54" \
    --baseline "$history/granite-pr53" --counters all
```

For a new capture follow the PR #51 procedure at `da5c43b` with
`--reuse-llama "$history/granite-pr53.json.gz"` and
`BASELINE="$history/granite-pr53"`.

## PR #55 expert Down locality and prefetch

At 2048 tokens, prefill reached **60,169 tok/s**, up 2.86% over PR #54.
At 4096 tokens the gain was 0.95%, putting Tensor Engine 23.13% ahead
of llama.cpp CUDA with Flash Attention on this fixture. All 645
fixed-input top-1 predictions matched PR #54.

Black measured [Tensor Engine at 275f048](../performance/history/granite-pr55.json.gz)
on the RTX 4070 Ti SUPER with Granite Q8_0, Q8_1 activations, F32 KV
and a 6144 MiB budget. Rates are medians of five passes after one warmup,
each with 128 fixed decode inputs. Both llama.cpp controls come from
the [PR #54 sweep](../performance/history/granite-pr54.json.gz).
The last column compares PR #55 with FA on.

### Prefill throughput in tokens per second

| Prompt | PR #54 | PR #55 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 26,076.25 | 26,045.93 | -0.12% | 18,490.71 | 18,792.73 | +38.60% |
| 512 | 51,338.75 | 51,295.31 | -0.08% | 37,736.87 | 46,509.82 | +10.29% |
| 1024 | 63,384.58 | 63,613.74 | +0.36% | 30,896.55 | 56,950.15 | +11.70% |
| 2048 | 58,496.33 | 60,168.67 | +2.86% | 24,369.32 | 54,400.72 | +10.60% |
| 4096 | 54,796.29 | 55,314.51 | +0.95% | 13,969.28 | 44,922.89 | +23.13% |

### Decode throughput in tokens per second

| Prompt | PR #54 | PR #55 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 747.26 | 746.16 | -0.15% | 615.64 | 596.42 | +25.11% |
| 512 | 680.26 | 679.46 | -0.12% | 556.15 | 529.25 | +28.38% |
| 1024 | 619.24 | 619.14 | -0.02% | 518.09 | 477.64 | +29.62% |
| 2048 | 529.71 | 529.64 | -0.01% | 454.99 | 402.26 | +31.67% |
| 4096 | 410.89 | 410.02 | -0.21% | 363.97 | 303.51 | +35.09% |

Decode varied by −0.01% to −0.21%, within the ±0.25% target.
The first two prompts use synchronous staging. At 1024 tokens there
is only one chunk, so reordering has no effect. Interleaving starts
to matter at 2048 and 4096 tokens with two and four chunks respectively.

### Separating weight reuse from latency hiding

The [Down microbenchmark](../performance/history/granite-pr55/ablation.csv)
uses 32,768 synthetic routes across 32 experts and an 8 × 160 × 4 grid.
Compute sampled one launch per variant with cache flushing and unlocked
clocks. The variants combine interleaved route chunks (`r`), a 128-byte
L2 prefetch hint (`p`) and three shared stages (`t`).

| Variant | DRAM read MB | L2 hit % | Long scoreboard | Time µs |
| --- | ---: | ---: | ---: | ---: |
| pt | 76.42 | 93.66 | 2.68 | 341 |
| rp | 37.45 | 96.60 | 2.90 | 372 |
| rt | 36.85 | 94.34 | 2.25 | 352 |
| rpt | 37.44 | 96.86 | 2.19 | 329 |

Interleaving nearly halved DRAM reads at fixed pipeline depth and
prefetch policy. Adding a third stage to `rp` reduced stalls with
similar traffic. The hint increased the aggregate hit rate even
though `rpt` read slightly more bytes than `rt`. Prefetch requests
change the mix of sectors counted in the hit rate. The comparison
therefore includes absolute misses and DRAM bytes.

### Nsight comparison with PR #54

The [Systems timeline](../performance/history/granite-pr55/timeline.csv.gz)
covers one 4096-token prefill with 412 launches, including 23 Down
launches. Down saved 1.335 ms (14.32%). This single instrumented run
and the five-pass throughput sweep measure different samples.

| Component | PR #54 ms | PR #55 ms |
| --- | ---: | ---: |
| Gate, up, SwiGLU and packing | 16.631 | 16.564 |
| Down | 9.323 | 7.988 |
| Expert total | 26.231 | 24.825 |
| Prefill wall time | 76.059 | 74.161 |

[Compute counters](../performance/history/granite-pr55/counters.csv.gz)
cover the first Down launch per configuration. Stalls are warp cycles
per issued instruction. MB denotes one million bytes.

| Down metric | PR #54 flushed | PR #55 flushed | PR #54 unflushed | PR #55 unflushed |
| --- | ---: | ---: | ---: | ---: |
| DRAM read MB | 74.60 | 37.39 | 74.39 | 37.20 |
| DRAM write MB | 113.45 | 113.35 | 128.13 | 135.74 |
| L2 sector misses | 2,335,460 | 1,168,320 | 2,324,310 | 1,161,102 |
| L2 hit % | 88.18 | 96.87 | 88.22 | 96.90 |
| Long scoreboard | 4.00 | 1.76 | 4.59 | 2.12 |
| Barrier | 2.13 | 1.59 | 2.38 | 1.71 |
| MIO throttle | 0.63 | 0.83 | 0.64 | 0.85 |
| Tensor activity % | 25.07 | 30.02 | 23.65 | 28.55 |

Down now uses 39 KiB of shared memory per block and 108 registers per
thread, retaining two blocks per SM without spills. Ordinary shared
load conflicts rose from zero to 100,905 for 16,344,279 load wavefronts
with flushing. Store conflicts remained zero. Gate/Up kept its 26 KiB
double buffer. The main gain came from fewer global reads, with some
additional shared-memory pressure. Weight reuse depends on similar
expert distributions across chunks.

### Inspect and reproduce

The [metadata](../performance/history/granite-pr55/metadata.json)
records the path and SHA-256 of the archive on black. It contains
the original profiles, sweep, sanitizer logs and microbenchmark sources
and counters. Compare the portable exports locally.

```bash
history=benchmarks/performance/history
python3 benchmarks/granite/prompt_sweep.py --show "$history/granite-pr55.json.gz"
python3 benchmarks/granite/nsight/report.py "$history/granite-pr55" \
    --baseline "$history/granite-pr54" --counters all
```

For a new capture follow the PR #51 procedure at `275f048` with
`--reuse-llama "$history/granite-pr54.json.gz"` and
`BASELINE="$history/granite-pr54"`.

## PR #57 shared Q8_1 dense GEMM

Granite now obtains the Tensor Core kernels for Q, K, V and output
projections from the [CUDA backend](../../tensor-engine-cuda/README.md#q8_1-activations-and-q8_0-weights).
The session still supplies packed weights and activations on its own
stream. Decode retains DP4A and the grouped expert path is unchanged.

The [PR #57 sweep](../performance/history/granite-pr57.json.gz) at
`b1ff4df` reused both llama.cpp controls from [PR #55](../performance/history/granite-pr55.json.gz).
PR #56 measured generic Int8 only. Black used Granite Q8_0, Q8_1 activations,
F32 KV and a 6144 MiB budget on the RTX 4070 Ti SUPER. Rates are medians
of five passes after one warmup, each with 128 fixed decode tokens.
The last column compares PR #57 with FA on.

### Prefill throughput in tokens per second

| Prompt | PR #55 | PR #57 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 26,045.93 | 25,893.09 | -0.59% | 18,490.71 | 18,792.73 | +37.78% |
| 512 | 51,295.31 | 51,333.74 | +0.07% | 37,736.87 | 46,509.82 | +10.37% |
| 1024 | 63,613.74 | 63,579.09 | -0.05% | 30,896.55 | 56,950.15 | +11.64% |
| 2048 | 60,168.67 | 60,298.88 | +0.22% | 24,369.32 | 54,400.72 | +10.84% |
| 4096 | 55,314.51 | 55,497.67 | +0.33% | 13,969.28 | 44,922.89 | +23.54% |

### Decode throughput in tokens per second

| Prompt | PR #55 | PR #57 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 746.16 | 745.31 | -0.11% | 615.64 | 596.42 | +24.96% |
| 512 | 679.46 | 680.27 | +0.12% | 556.15 | 529.25 | +28.53% |
| 1024 | 619.14 | 618.50 | -0.10% | 518.09 | 477.64 | +29.49% |
| 2048 | 529.64 | 529.83 | +0.04% | 454.99 | 402.26 | +31.72% |
| 4096 | 410.02 | 410.97 | +0.23% | 363.97 | 303.51 | +35.41% |

All 645 top-1 predictions matched PR #55. The largest prefill decrease
was 0.59% at 128 tokens. Decode stayed within ±0.25%. These runs show
similar Granite throughput overall. The [generic benchmark](../performance/README.md#dense-q8_0-products)
measures the separate benefit of making this kernel available to other users.

## PR #58 shared grouped GEMM

The [PR #58 sweep](../performance/history/granite-pr58.json.gz) at
`ca6e791` reused [PR #57](../performance/history/granite-pr57.json.gz)
and its two llama.cpp CUDA controls. Black ran Granite 3.1 1B A400M
with Q8_0 weights, Q8_1 activations, F32 KV and a 6144 MiB budget on
an RTX 4070 Ti SUPER. Each rate is the median of five passes after
one warmup with 128 fixed decode tokens per pass.

### Prefill throughput in tokens per second

| Prompt | PR #57 | PR #58 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 25,893.09 | 26,082.71 | +0.73% | 18,490.71 | 18,792.73 | +38.79% |
| 512 | 51,333.74 | 51,400.67 | +0.13% | 37,736.87 | 46,509.82 | +10.52% |
| 1024 | 63,579.09 | 63,880.67 | +0.47% | 30,896.55 | 56,950.15 | +12.17% |
| 2048 | 60,298.88 | 60,553.09 | +0.42% | 24,369.32 | 54,400.72 | +11.31% |
| 4096 | 55,497.67 | 56,223.50 | +1.31% | 13,969.28 | 44,922.89 | +25.16% |

### Decode throughput in tokens per second

| Prompt | PR #57 | PR #58 | Change | llama.cpp FA off | llama.cpp FA on | vs FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 745.31 | 746.58 | +0.17% | 615.64 | 596.42 | +25.18% |
| 512 | 680.27 | 680.66 | +0.06% | 556.15 | 529.25 | +28.61% |
| 1024 | 618.50 | 619.84 | +0.22% | 518.09 | 477.64 | +29.77% |
| 2048 | 529.83 | 529.44 | -0.07% | 454.99 | 402.26 | +31.62% |
| 4096 | 410.97 | 410.94 | -0.01% | 363.97 | 303.51 | +35.40% |

All 645 top-1 predictions matched PR #57. Prefill rose by 0.13–1.31%
and decode stayed within ±0.22%. Small differences between runs may
reflect timing variation. The [standalone results](../performance/README.md#grouped-q8-products)
compare grouped and selected products outside Granite.

## PR #63 weighted Down fusion

[PR #63](../performance/history/granite-pr63.json.gz) at `bc15ebb`
measured the optional weighted Down kernel on black. The last stored
Granite baseline was [PR #58](../performance/history/granite-pr58.json.gz).
The same Q8_0 model, Q8_1 activations, F32 KV, 6144 MiB budget and
RTX 4070 Ti SUPER were used. Both llama.cpp controls were reused.
Rates are medians in tokens per second for five fixed-token runs
after warmup. Each has 128 decode steps. The table compares all five
sets of 129 predictions with the saved ordered predictions. The final
column counts positions that varied between repetitions.

| Prompt | #58 prefill | #63 prefill | Change | #58 decode | #63 decode | Change | Matches | Variable positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 26,082.71 | 26,475.04 | +1.50% | 746.58 | 746.48 | -0.01% | 634/645 | 3 |
| 512 | 51,400.67 | 50,388.53 | -1.97% | 680.66 | 680.12 | -0.08% | 635/645 | 5 |
| 1024 | 63,880.67 | 62,442.44 | -2.25% | 619.84 | 619.45 | -0.06% | 645/645 | 0 |
| 2048 | 60,553.09 | 62,604.20 | +3.39% | 529.44 | 530.12 | +0.13% | 645/645 | 0 |
| 4096 | 56,223.50 | 58,217.09 | +3.55% | 410.94 | 410.91 | -0.01% | 645/645 | 0 |

Long prompts benefited in this sweep. At 512 and 1024 tokens prefill
slowed down. Decode stayed within 0.13%. The benchmark replays fixed
tokens so prediction changes do not change subsequent inputs. The
ordinary sweep still rejects variation between runs. Atomic Down
is opt-in because the accumulation order can change top-1 predictions.

```sh
python3 -B benchmarks/granite/prompt_sweep.py --fused-down \
  --model "$M" --llama-build "$B" \
  --reuse-llama benchmarks/performance/history/granite-pr58.json.gz \
  --output fused-down.json.gz
```

## PR #64 automatic Down selection

[PR #64](../performance/history/granite-pr64.json.gz) at `25cae2c`
selects ordered Down for batches below 2048 tokens and fused Down
from 2048. The later generic chain packing and route reuse changes
are independent of Granite's packed execution path. PR #62 recorded
only generic chains. We used the last saved
[ordered Granite sweep (#58)](../performance/history/granite-pr58.json.gz)
and the [forced fusion sweep (#63)](../performance/history/granite-pr63.json.gz)
including its two llama.cpp CUDA controls.

Black ran Granite 3.1 1B A400M on an RTX 4070 Ti SUPER with Q8_0
weights, Q8_1 activations, F32 KV and a 6144 MiB budget. Results
are medians of five repetitions after one warmup with 128 fixed
decode tokens. Automatic and forced fusion sweeps retain predictions
for each repetition. Use `--ordered-down` to force reproducible
selection order or `--fused-down` to force multi-row fusion.

### Prefill in tokens per second

| Prompt | #58 ordered | #63 fused | #64 auto | vs #58 | vs #63 | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 26,082.71 | 26,475.04 | 25,955.62 | -0.49% | -1.96% | 18,490.71 | 18,792.73 |
| 512 | 51,400.67 | 50,388.53 | 51,356.68 | -0.09% | +1.92% | 37,736.87 | 46,509.82 |
| 1024 | 63,880.67 | 62,442.44 | 64,150.05 | +0.42% | +2.73% | 30,896.55 | 56,950.15 |
| 2048 | 60,553.09 | 62,604.20 | 62,612.91 | +3.40% | +0.01% | 24,369.32 | 54,400.72 |
| 4096 | 56,223.50 | 58,217.09 | 58,229.83 | +3.57% | +0.02% | 13,969.28 | 44,922.89 |

### Decode in tokens per second

| Prompt | #58 ordered | #63 fused | #64 auto | vs #58 | vs #63 | llama.cpp FA off | llama.cpp FA on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 746.58 | 746.48 | 746.50 | -0.01% | +0.00% | 615.64 | 596.42 |
| 512 | 680.66 | 680.12 | 679.89 | -0.11% | -0.03% | 556.15 | 529.25 |
| 1024 | 619.84 | 619.45 | 619.81 | -0.01% | +0.06% | 518.09 | 477.64 |
| 2048 | 529.44 | 530.12 | 530.20 | +0.14% | +0.01% | 454.99 | 402.26 |
| 4096 | 410.94 | 410.91 | 411.40 | +0.11% | +0.12% | 363.97 | 303.51 |

All 3,225 top-1 predictions matched the saved ordered predictions.
Atomic sums can still vary across launches. At 512 and 1024 tokens,
prefill recovered to within 0.42% of #58. At 128 tokens #63 had been
faster, but predictions had varied. The automatic path kept the two
longest prompts within 0.02% of #63. The thresholds reflect measurements
on this GPU.

```sh
python3 -B benchmarks/granite/prompt_sweep.py --model "$M" --llama-build "$B" \
  --reuse-llama benchmarks/performance/history/granite-pr63.json.gz \
  --output auto-down.json.gz
```

## Mixed graph replay

PR #160 runs Granite 3.1 1B A400M Instruct Q8_0 on black (RTX 4070 Ti
SUPER) with Q8_1 activations, ordered Down and a 6 GiB budget. Every
step includes generic dense and grouped CUDA products where applicable,
plus embedding, rotary, KV updates, attention, routing and token selection.
The prepared modes share a fixed KV capacity of prompt length plus 128,
a persistent input and output, and scratch reused between shapes.

- **direct** submits each kernel separately with prepared buffers.
- **existing** uses the previous Q8Session step path. It allocates prefill
  scratch, grows contiguous KV and captures decode on demand after reset.
- **replay** records the entire prompt and one decode step as two CUDA
  graphs once. Reset keeps both executables and their bindings.

Use the same Q8 export as the paged KV benchmark. The recorded
`weights.bin` SHA-256 is
`647eb0fb183483e336d008983916dbc9723555e80009fcac8a43731157802670`.

```sh
cargo build --release --locked -p tensor-engine-llm --features cuda --example granite_replay
bin=target/release/examples/granite_replay
$bin --check
$bin > replay.csv
python3 benchmarks/granite/replay.py replay.csv
```

[Raw measurements](history/replay/black.csv) include the first pass.
Rates use the median elapsed time of five subsequent passes, each starting
with an empty prefix and using repeated `tokens.txt` inputs, followed by
128 teacher-forced steps. Timing includes the token upload and prediction
readback. Setup follows weight upload and is excluded from rates. Existing
mode performs setup inside the timed steps. Peak counts live weights, KV
including overlapping growth, I/O and scratch. It excludes CUDA context,
graph metadata and allocator reserves.

| Prompt | Mode | Setup ms | Prefill tok/s | Decode tok/s | Peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | direct | 0.106 | 27022.5 | 656.58 | 1387.18 |
| 128 | existing | 0.000 | 25836.6 | 749.84 | 1390.69 |
| 128 | replay | 1.519 | 28227.1 | 752.60 | 1387.18 |
| 512 | direct | 0.215 | 62911.9 | 610.55 | 1447.96 |
| 512 | existing | 0.000 | 53902.4 | 692.00 | 1498.69 |
| 512 | replay | 1.030 | 64468.6 | 695.16 | 1447.96 |
| 1024 | direct | 0.370 | 82804.5 | 566.56 | 1528.99 |
| 1024 | existing | 0.000 | 63837.1 | 635.25 | 1642.69 |
| 1024 | replay | 1.356 | 83979.5 | 638.67 | 1528.99 |
| 2048 | direct | 0.705 | 77397.0 | 499.21 | 1691.10 |
| 2048 | existing | 0.000 | 60667.2 | 550.32 | 1930.69 |
| 2048 | replay | 1.568 | 78162.3 | 556.16 | 1691.10 |
| 4096 | direct | 1.334 | 70007.2 | 403.79 | 2015.31 |
| 4096 | existing | 0.000 | 56068.5 | 435.83 | 2506.69 |
| 4096 | replay | 2.240 | 70105.2 | 440.61 | 2015.31 |

Replay improved decode by 9.12–14.62% over direct submission. Against
existing decode replay, the difference was 0.37–1.10%. At 4096 tokens,
prefill improved 25.03% over existing execution and 0.14% over prepared
direct execution. Most of the gain there came from persistent buffers.
The small differences may be within run-to-run variation. Both prepared
modes used the same logical peak, 19.60% below existing at 4096 tokens.

Each mode matched all 3,225 measured predictions against the corresponding
direct warmup. The separate check changes inputs after reset, appends
different prepared shapes, rejects invalid requests and verifies graph
counts. Compute Sanitizer memcheck reported zero errors.

## Paged KV cache

PR #146 compares contiguous and paged KV on black (RTX 4070 Ti SUPER,
16,376 MiB, Linux, CUDA 13.1) with Granite 3.1 1B A400M Instruct Q8_0.
Each worker owns a 3 GiB Q8 session with ordered Down, its own weights
and a private stream. Workers share the page pool. Inputs repeat
`tokens.txt` for the prompt and 128 teacher-forced decode steps.

Run from the repository root with an empty output directory named `model`
or use a previously exported Q8 model there.

```sh
python3 tensor-engine-llm/examples/granite/export.py "$MODEL" model --q8
cargo build --locked --release -p tensor-engine-llm --features cuda --example paged_kv
bin=target/release/examples/paged_kv
$bin --cancel > cancel.csv
$bin > paged.csv
$bin --large-paged > large.csv
python3 benchmarks/granite/paged_kv.py < paged.csv
python3 benchmarks/granite/paged_kv.py < large.csv
```

Each cell shows contiguous → paged. Throughput is the median of three
aggregate rates measured from the first start to the last completion of
each phase. Workers warm up once and synchronize before both phases.
Trials alternate execution order and trim idle pages between runs.
Decode includes the first capture and cache growth. Peak is the sum of
session high-water marks for device buffers, including weights, workspace
and simultaneous old and new KV allocations. It bounds concurrent live
buffer usage and excludes CUDA runtime and allocator overhead. Final KV
includes the address table. Times varied on the shared GPU, especially
for short prompts. Small timing differences are inconclusive.

| Queries | Prompt | Prefill tok/s | Decode tok/s | Peak MiB | Final KV MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 12453.2 → 23164.0 (+86.0%) | 592.2 → 551.8 (-6.8%) | 1390.7 → 1379.0 (-0.8%) | 24.0 → 24.0 (+0.0%) |
| 1 | 512 | 26407.6 → 26196.6 (-0.8%) | 285.1 → 283.9 (-0.4%) | 1498.7 → 1436.0 (-4.2%) | 96.0 → 60.0 (-37.5%) |
| 1 | 1024 | 33438.6 → 33433.9 (-0.0%) | 279.4 → 269.8 (-3.4%) | 1642.7 → 1517.0 (-7.7%) | 192.0 → 108.0 (-43.7%) |
| 1 | 2048 | 39260.7 → 33418.2 (-14.9%) | 265.1 → 248.7 (-6.2%) | 1930.7 → 1679.1 (-13.0%) | 384.0 → 204.0 (-46.9%) |
| 1 | 4096 | 43449.3 → 35572.0 (-18.1%) | 300.3 → 227.9 (-24.1%) | 2506.7 → 2003.3 (-20.1%) | 768.0 → 396.0 (-48.4%) |
| 2 | 128 | 13962.1 → 18292.0 (+31.0%) | 384.7 → 363.4 (-5.5%) | 2781.4 → 2757.9 (-0.8%) | 48.0 → 48.0 (+0.0%) |
| 2 | 512 | 29499.3 → 29465.9 (-0.1%) | 344.8 → 335.3 (-2.8%) | 2997.4 → 2871.9 (-4.2%) | 192.0 → 120.0 (-37.5%) |
| 2 | 1024 | 47957.4 → 54095.5 (+12.8%) | 525.7 → 453.4 (-13.7%) | 3285.4 → 3034.0 (-7.7%) | 384.0 → 216.0 (-43.7%) |
| 2 | 2048 | 46096.0 → 55948.6 (+21.4%) | 401.4 → 392.2 (-2.3%) | 3861.4 → 3358.2 (-13.0%) | 768.0 → 408.0 (-46.9%) |
| 2 | 4096 | 44634.0 → 43988.3 (-1.4%) | 339.4 → 318.4 (-6.2%) | 5013.4 → 4006.6 (-20.1%) | 1536.0 → 792.0 (-48.4%) |
| 4 | 128 | 27533.1 → 23083.4 (-16.2%) | 675.5 → 607.8 (-10.0%) | 5562.8 → 5515.8 (-0.8%) | 96.0 → 96.0 (+0.0%) |
| 4 | 512 | 67563.2 → 67517.7 (-0.1%) | 874.4 → 843.8 (-3.5%) | 5994.8 → 5743.8 (-4.2%) | 384.0 → 240.0 (-37.5%) |
| 4 | 1024 | 79829.7 → 78629.0 (-1.5%) | 785.5 → 765.4 (-2.6%) | 6570.8 → 6068.0 (-7.7%) | 768.0 → 432.0 (-43.7%) |
| 4 | 2048 | 73309.8 → 73114.9 (-0.3%) | 682.2 → 649.7 (-4.8%) | 7722.8 → 6716.4 (-13.0%) | 1536.0 → 816.0 (-46.9%) |
| 4 | 4096 | — → 36700.8 | — → 264.9 | — → 8013.2 | — → 1584.0 |

The contiguous four-query run at 4096 tokens failed with
`CUDA_ERROR_OUT_OF_MEMORY` during decode. Its growth may require 10,027 MiB
across sessions. The separate paged run started with 9,420 MiB free and
completed all three trials. Use `--large-both` to compare both modes on
a GPU with more free memory. Paging reduced peak bytes by up to 20.1%
in paired cases. Decode throughput fell in all 14 pairs. The contiguous
path remains the default.

The [paired trials](history/paged-kv/paged.csv) and
[large paged run](history/paged-kv/large.csv) recorded one capture per
sequence and no prediction mismatches. The large run used a single
contiguous session as the reference. The [cancellation check](history/paged-kv/cancel.csv)
filled three pages, verified that the next allocation failed, cancelled
a sequence after a decode launch and recovered both its pages. The
surviving sequence retried successfully and the restarted sequence
reused the other page. Both matched the contiguous reference. Drop and
reset returned all three pages and trim released the idle storage.

## Continuous batching

PR #147 ran on black with the Granite Q8 model and GPU from the
[paged KV test](#paged-kv-cache). With the exported model under
`model/` at the repository root, run the following commands.

```sh
cargo run --release --locked -p tensor-engine-llm --features cuda --example continuous_batch
cargo test --release --locked -p tensor-engine-llm --features cuda --example continuous_batch -- --ignored
```

Sixteen requests cycle through prompt lengths 17, 65, 128 and 31 and
generation lengths 16, 32, 8 and 24. Each available slot takes the next
request before the next step. Each prompt contributes up to 64 rows.
The [single-run measurements](history/continuous-batch/black.csv) include
admission, prefill and generation of 320 tokens. They exclude model
upload, batch construction and reference checks. All rows use the new
batch API, including the one-slot case.

| Slots | Iterations | Elapsed ms | Generated tokens/s | Peak active pages | Pages reused |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 328 | 561.0 | 570 | 9 | 75 |
| 2 | 164 | 502.5 | 637 | 15 | 69 |
| 4 | 91 | 361.7 | 885 | 23 | 61 |
| 8 | 57 | 248.5 | 1288 | 40 | 44 |

The staggered test adds a long prompt during decode, cancels a later
prompt after one chunk, recovers four pages and reuses its slot for an
EOS-terminated request. All 17 emitted tokens matched independent
generation. No pages remained active.

On the 16-request workload, the single-slot run matched 315/320 tokens
from independent unchunked sessions. The two-, four- and eight-slot runs
each matched 293/320. Feeding each actual prefix back into the independent
session raised agreement to 318/320 and 315/320 respectively. A changed
greedy prediction also changes later inputs. To test isolation with
multi-row kernels, the example runs each prompt alongside a separate
companion request. All three multi-slot runs matched that control on
320/320 tokens. Chunking and switching between single-row and grouped
kernels can change results. Exact equivalence across those paths remains
unverified.

## Expert parallelism

PR #148 compares the existing ordered continuous batch with the same
workload split across expert workers. The [saved run](history/expert-parallel/black.csv)
used black's single RTX 4070 Ti SUPER. Each rank had its own stream and
weight shard on ordinal zero. Physical peer transfers, link throughput
and multi-GPU speedup remain untested.

Use the exported Granite model from the [paged KV test](#paged-kv-cache).
The example runs the unsharded control and each successive prefix of the
peer list. The default list is `0,0`. With two physical GPUs, use the
second command to select ordinal 1 as a peer of ordinal 0.

```sh
cargo run --release --locked -p tensor-engine-llm --features cuda --example expert_parallel
TE_EXPERT_PEERS=1 cargo run --release --locked -p tensor-engine-llm --features cuda --example expert_parallel
```

The workload mixes prefill and decode with four slots, 64-row prompt
chunks, cancellation and replacement. Elapsed time covers a single run
after loading weights. All 41 generated tokens, request IDs and finish
flags matched the control. The control required a budget above 1 GiB
and ran with 3 GiB. Each distributed rank had a 1 GiB budget. Total
weight storage remained 1,420,500,160 bytes in each configuration.

| Ranks | Elapsed ms | Expert MiB by rank | Routes by rank | Input MiB by rank | Output MiB by rank |
| ---: | ---: | --- | --- | --- | --- |
| 1 | 63.64 | 1224 | — | — | — |
| 2 | 74.71 | 612 / 612 | 39519 / 40689 | 43.33 / 44.62 | 154.37 / 158.94 |
| 3 | 74.50 | 420.75 / 420.75 / 382.50 | 27563 / 26945 / 25700 | 30.23 / 29.54 / 28.20 | 107.67 / 105.25 / 100.39 |

The primary also held 130.69 MiB of shared weights. Each worker reserved
about 11.43 MiB of expert workspace. Input and output are logical CUDA
copy payloads, including primary-local copies. For both sharded runs,
80,208 routes required 962,496 bytes of explicit host transfers for
global IDs, local IDs and the output permutation. The extra dispatch
work increased elapsed time on one GPU. Compute Sanitizer memcheck
reported zero errors.

## Device ownership and retry

PR #161 used two ranks per batch on GPU 0 of black (RTX 4070 Ti SUPER)
with the Granite Q8 export from [mixed graph replay](#mixed-graph-replay).
Each batch had two slots, 16 rows per chunk and a 12-page pool limit.
Run from the repository root with the export in `model/`.

```sh
cargo test --locked --release -p tensor-engine-llm --features cuda --lib device_ownership -- --ignored --nocapture
cargo test --locked -p tensor-engine-runtime --lib budgets
```

| Reservation | Bytes |
| --- | ---: |
| Both ranks including shared weights and rank workspace | 1,423,592,896 |
| Maximum iteration workspace on primary | 3,501,480 |
| Each KV page including its table entry | 1,572,872 |
| One batch with three pages reserved | 1,431,812,992 |
| Two batches sharing three pages | 2,858,907,368 |
| After dropping the last batch | 0 |

The test denies admission before shard allocation and after rank setup,
then forces a page limit failure on the second sequence during both initial
allocation and prefix growth. Retry matches uninterrupted predictions.
With two batches, cancelling one request frees capacity for the other.
The surviving batch finishes after the first drops. Compute Sanitizer
memcheck with full leak checking reported zero errors and zero leaked bytes.

The runtime tests use two distinct logical device IDs and eight concurrent
callers. Physical multi-GPU transfers remain unverified on this single-GPU host.

## Partitioned attention

Run the [comparison](../../tensor-engine-llm/examples/partitioned_attention.rs)
on a Linux CUDA host with GPU 0 available.

```sh
cargo run --release --locked -p tensor-engine-llm --features cuda --example partitioned_attention
```

On black (one RTX 4070 Ti SUPER), each partition owned a separate KV
allocation and stream on GPU 0. The complete cache used one stream and
normalized directly. Both paths used Float32 for Q, K, V, scores, softmax
and accumulation. An independent two-pass CPU implementation checked both.

Across [40 cases](history/partitioned-attention/black.csv), the largest
absolute difference between CUDA outputs was 1.1921e-7 and the largest
relative L2 difference was 1.2675e-6. Against CPU, the maximum absolute
errors were 1.3411e-7 (complete) and 1.4902e-7 (partitioned). All were
below the absolute tolerance of 2e-5. The masks exposed all keys, growing
prefixes, sparse subsets, only the last key or no keys. Fully hidden
rows and empty caches returned exact zeros. A separate test checked
scores of ±10000 and masked NaNs. Cancellation after the first submission
and a denied scratch reservation both allowed retry with the same KV.

Each call processed four query rows with eight query heads. Times below
are medians of seven calls after one warmup with all keys visible. They
include scratch allocation, query and mask uploads, computation, copies,
result download and synchronization. Initial KV upload is excluded.

| KV lengths | Width | KV heads | Complete µs | Split µs | Complete peak B | Split peak B | Partial B/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 + 0 | 32 | 1 | 12.72 | 31.50 | 8201 | 29714 | 1088 |
| 0 + 1 + 0 | 64 | 2 | 22.93 | 53.01 | 17412 | 84502 | 4224 |
| 1 + 29 + 2 + 33 | 32 | 8 | 21.64 | 54.23 | 141572 | 188676 | 3264 |
| 64 + 64 | 64 | 2 | 31.54 | 41.69 | 147968 | 189952 | 2112 |
| 1 + 31 + 0 + 225 | 128 | 4 | 49.27 | 84.81 | 1086468 | 1268749 | 12480 |
| 513 + 2 + 509 | 256 | 2 | 176.92 | 127.01 | 4263936 | 4527616 | 16512 |
| 1 + 255 + 768 + 3072 | 64 | 4 | 409.26 | 344.32 | 8421376 | 8513536 | 6336 |
| 32 × 128 | 64 | 2 | 402.47 | 440.43 | 4227072 | 5021696 | 65472 |

Peaks are separate device budget high-water marks for KV and working
buffers, excluding driver and allocator overhead. Partial bytes count the
records from other ranks per query token, (ranks − 1) × heads × (width + 2)
× 4. Host transfers also include one query per rank, the partitioned byte
mask and one output. All rank copies were local. These measurements do
not establish physical peer bandwidth or multi-GPU scaling.
