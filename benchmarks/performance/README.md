# Performance evaluation plan

Track the cost of the same computation across releases. First find the best
placement for each shape, then compare each placement with its own history.
Keep the small cases even when they favor the CPU. They show the cost of
launching work and transferring weights.

## Running on black

Launch timed commands on a P-core with `benchmarks/performance/on-black`.
Build first, then run the binary through the wrapper. It checks Linux's
P-core list, pins the process and its children to logical CPU 8 and
rejects unverified CPUs. Record the CPU number with each result. Set
`TE_BLACK_CPU` to another verified P-core only when needed. Keep the
same affinity across comparison runs. For parallel CPU workloads, a
single pinned core measures contention on that core.

## Test matrix

| Level | Case | Timed work | Placement |
| --- | --- | --- | --- |
| Single operation | `direct` | Float32 matrix product | Four row splits |
| Pipeline | `pipeline` | Graph computing a product, bias addition and elementwise square | Four row splits |
| Specialized kernel | `int8` | Float32 inputs, Int8 weights, block quantization and integer products | Four row splits |
| Application model | `regression` | Two-layer inference with a squared hidden layer and eight outputs | Four row splits |
| Oversized matrix | `stream` | Independent column tiles of a wider Float32 product | Four row splits |
| Calibration | [Operator costs](#operator-costs-for-device-placement) | Individual operations, transfers and synchronization | CPU and CUDA by residency |
| Runtime placement | `budget` | Two products, two squares and a sum with live intermediates | Automatic, including CPU fallback |
| Application | [ClickHouse](#concurrent-clickhouse-tensor-queries) | Concurrent queries with a tensor graph on one GPU | 1 to 32 clients |
| Application | [Granite](../granite/README.md) | Fixed-token prompt processing and decoding against llama.cpp | CPU, budgeted CUDA, full CUDA llama.cpp |

The [fixed-split harness](../../tensor-engine-cuda/examples/performance/cases.rs)
assigns the first rows to one CPU worker and the remainder to CUDA.
CPU/GPU fractions are 1/0, 0/1, 1/3–2/3 and 2/3–1/3. These describe
**input rows**. Both partitions have the same number of operations per row.
Mixed runs execute concurrently and include worker creation and joining.
The host supplies the buffers in every case. GPU-only graph runs check
that every graph operation reached the device.

The regression workload is synthetic. For a real model use the Granite
runner below. The [Granite CUDA sweep](../granite/README.md#cuda-budget-sweep)
uses one sequence and varies the device budget. Each session keeps its
own KV cache. The scheduler chooses placement for each operation.
For future fused LLM kernels, compare the fused and generic graphs on the
same inputs, record numerical error, then rerun the application benchmark.

## Shapes and memory

For `X[M,K] × W[K,N]`, M is the batch size. In the regression case N
is the hidden width. The output projection has shape `[N,8]`.

| M | K | N | Question |
| ---: | ---: | ---: | --- |
| 3 | 128 | 128 | How much does dispatch cost? |
| 96 | 1024 | 1024 | How much work amortizes the uploads? |
| 768 | 1024 | 1024 | What changes with a larger batch? |
| 96 | 4096 | 1024 | What does a longer reduction cost? |
| 96 | 1024 | 4096 | What does a wider output cost? |
| 96 | 2048 | 2048 | How does a square product compare at the same weight size? |

The standard suite adds a four-tile smoke case to these 24 cases.
The separate `large` profile multiplies three rows by a logical
`[16384,278528]` matrix (17 GiB). It generates 272 distinct 64 MiB
weight tiles on demand. Each tile covers 1,024 adjacent output columns.
All columns are computed and checked. A sample sums the timed calls for
all tiles, including repeated input uploads. It excludes tile generation,
disk I/O and assembly of a contiguous output. The working set stays bounded
even when the full matrix exceeds VRAM. This measures explicit application
tiling. The runtime's [budget sweep](../cuda-budget/README.md) separately
tests eviction, reloading and fallback within a graph.

## Focused Int8 comparison

Use `int8` to run the six direct Int8 cases from the release suite.
The separate `int8-pipeline` profile uses the same inputs with a graph
that adds a bias and squares the product. Both profiles check the output
against the CPU and use the four row splits. The release set is unchanged.

```bash
python3 benchmarks/performance/run.py int8 /tmp/int8.json.gz
python3 benchmarks/performance/run.py int8-pipeline /tmp/int8-pipeline.json.gz
d=benchmarks/performance/history/cuda-int8-mma
python3 benchmarks/performance/compare.py "$d/before.json.gz" "$d/after.json.gz"
python3 benchmarks/performance/compare.py "$d/pipeline-before.json.gz" "$d/pipeline-after.json.gz"
```

### Tensor Core results on black

The [direct baseline](history/cuda-int8-mma/before.json.gz) at `e45bbc6`
and [pipeline baseline](history/cuda-int8-mma/pipeline-before.json.gz) at
`7250bd1` use the original CUDA kernels. The new [direct](history/cuda-int8-mma/after.json.gz)
and [pipeline](history/cuda-int8-mma/pipeline-after.json.gz) runs use
`fb25839` on the same RTX 4070 Ti SUPER. The two baseline commits add benchmark support only.
The table gives GPU-only median milliseconds over 31 runs after five
warmups, including uploads, quantization and the output download.

| M × K × N | Direct before | After | Change | Pipeline before | After | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 128 × 128 | 0.0227 | 0.0227 | 0.0% | 0.0437 | 0.0428 | −2.1% |
| 96 × 1024 × 1024 | 0.3279 | 0.2131 | −35.0% | 0.3345 | 0.2304 | −31.1% |
| 768 × 1024 × 1024 | 1.6387 | 0.8134 | −50.4% | 1.5722 | 0.7816 | −50.3% |
| 96 × 4096 × 1024 | 0.9686 | 0.5221 | −46.1% | 0.9886 | 0.5605 | −43.3% |
| 96 × 1024 × 4096 | 1.0506 | 0.6056 | −42.4% | 1.0675 | 0.6125 | −42.6% |
| 96 × 2048 × 2048 | 0.9595 | 0.5170 | −46.1% | 0.9744 | 0.5307 | −45.5% |

The three-row case uses the fallback. Transfers were identical before
and after for every split. Maximum absolute error was zero for the
integer-valued fixture. Mixed runs varied in both directions. For
96 × 4096 × 1024 with 64 CPU rows, direct latency increased 24.2%.
Even the unchanged CPU-only direct path for 768 × 1024 × 1024 varied
from 5.52 to 14.26 ms between runs. These runs do not establish a
consistent benefit for mixed placement.

## Dense Q8_0 products

The `q8` profile compares a Float32 input with a column-major Q8_0
weight matrix. The [baseline](history/cuda-q81/before.json.gz) at
`b33db4c` adds the fixture to develop after PRs 31 and 32. It uses
`Device::upload` and the original Float32 activation scales. The
[Q8_1 run](history/cuda-q81/after.json.gz) at `b1ff4df` selects
`Device::upload_q81`. PR #55 had no generic Q8_0 sweep. For the application
comparison see [Granite PR #57](../granite/README.md#pr-57-shared-q8_1-dense-gemm).

GPU-only median milliseconds on black (RTX 4070 Ti SUPER) include
uploading both inputs, splitting weights for Q8_1, activation packing,
the product and downloading the result. Each placement runs 31 times
after five warmups. The fixture uses integer activations with unit
scale and signed binary16 weight scales. All outputs matched the CPU
exactly and transfer counts were unchanged. Arbitrary Float32 inputs
can round differently between the two modes.

| M × K × N | Original ms | Q8_1 ms | Time change |
| --- | ---: | ---: | ---: |
| 3 × 128 × 128 | 0.0229 | 0.0221 | −3.5% |
| 96 × 1024 × 1024 | 0.4215 | 0.2312 | −45.1% |
| 768 × 1024 × 1024 | 2.4417 | 0.9630 | −60.6% |
| 96 × 4096 × 1024 | 2.0006 | 0.6056 | −69.7% |
| 96 × 1024 × 4096 | 1.4885 | 0.7361 | −50.5% |
| 96 × 2048 × 2048 | 2.0250 | 0.6330 | −68.7% |

Mixed placement results varied. With 256 CPU rows and 512 GPU rows
at K = N = 1024, median latency rose from 4.212 to 7.192 ms (+70.8%).
The [affinity experiment](history/cuda-q81/affinity.csv.gz) limits
both threads to one pair of logical CPUs on the i7-14700KF. With
CPUs 8 and 10, the same split took 2.444 and 2.616 ms (+7.0%).
With CPUs 16 and 17 it took 7.241 and 7.213 ms (−0.4%). The choice
of cores strongly affects this case. The experiment does not identify
where the OS scheduled each thread during the original runs.

```bash
python3 benchmarks/performance/run.py q8 /tmp/q8.json.gz
d=benchmarks/performance/history/cuda-q81
python3 benchmarks/performance/compare.py "$d/before.json.gz" "$d/after.json.gz"
# On black, run at each of the two revisions above.
cargo build --release --locked -p tensor-engine-cuda --example performance
for cpus in 8,10 16,17; do
    taskset -c "$cpus" target/release/examples/performance q8 768 1024 1024 1 5 31 all
done
```

## Resident graph chains on Metal

The [runtime pipeline](../../tensor-engine-runtime/docs/memory-management.md#chaining-resident-graphs)
lets a token's graphs share a queue and replay structural plans. This Mac
M4 Pro experiment uses a local two-layer synthetic Qwen4 Wide checkpoint
with 1,024 hidden units, eight experts and two active experts per layer.
It fits in memory. The figures do not predict full-size model throughput.

| Prompt | Metal path | Prefill tok/s | Decode tok/s | Prefill wait ms | Decode wait ms/token |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | TE saved | 148.9 | 128.2 | — | — |
| 32 | TE before | 137.2 | 121.5 | 92.74 | 3.581 |
| 32 | TE pipeline | 217.5 | 197.0 | 18.82 | 0.941 |
| 32 | llama.cpp saved | 11,653 | 838.6 | — | — |
| 128 | TE saved | 144.9 | 125.3 | — | — |
| 128 | TE before | 139.0 | 120.3 | 377.44 | 3.512 |
| 128 | TE pipeline | 215.7 | 182.6 | 106.92 | 0.660 |
| 128 | llama.cpp saved | 33,127 | 844.6 | — | — |

All [runs](resident-pipeline/wide.csv) agree on the prompt prediction and
all 16 fixed-continuation predictions for each length. At 128 tokens the
pipeline reused 15,088 of 15,960 plans across six runs. The two TE binaries
uploaded the same 423,262,976 logical bytes and downloaded 408 bytes each.
The combined changes improved throughput by 55.2% and 51.8% versus the
fresh baseline. TE still processes prompts token by token. llama.cpp batches
the prompt and remains 154 times faster on prefill and 4.6 times on decode.

Speed uses median durations from runs 2–6. Wait uses separate traces from
runs 2–4, summing host time inside Metal command buffer completion calls
for each phase before taking the median. One queue drain can check several
command buffers. The saved 5df4a24 sweeps have no wait intervals. Blank
values mean unmeasured. The fresh baseline uses f76079d with the same
wait instrumentation as the pipeline.

### Reproducing the Wide comparison

The Qwen4 client was local work outside develop. The checkpoint and the
client are prerequisites. The SHA-256 of test.safetensors was
`9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f`.
Use a scratch copy of that client with the runtime in #204. Both variants
use the same timed regions, release build, 512 MiB budget and input IDs.
The [timing patch](resident-pipeline/timing.patch) marks phase boundaries
after timing each result. The [client patch](resident-pipeline/qwen4.patch)
changes submission and finalization only. It retains the existing graph
builder, operations, weights and cache keys.

```sh
bench=$PWD/benchmarks/performance/resident-pipeline
out=$(mktemp -d)
git apply "$bench/timing.patch"
cargo build --release --locked -p tensor-engine-llm --features qwen4 --example qwen4
cp target/release/examples/qwen4 "$out/before"
git apply "$bench/qwen4.patch"
cargo build --release --locked -p tensor-engine-llm --features qwen4 --example qwen4
cp target/release/examples/qwen4 "$out/after"
(cd "$out" && sh "$bench/run.sh" "$WIDE_MODEL")
python3 "$bench/collect.py" "$out" "$SAVED_SWEEP" > "$out/wide.csv"
```

Set WIDE_MODEL to the absolute checkpoint directory and SAVED_SWEEP
to the original metal-5df4a24.csv. The [runner](resident-pipeline/run.sh)
enables TE_METAL_TIMELINE only for wait measurements. The
[collector](resident-pipeline/collect.py) checks predictions and preserves
cold runs. Graph and plan counts are process totals repeated for each row.

## Grouped Q8 products

[PR #58 samples](history/grouped-pr58/grouped.csv) on black compare two CUDA paths
at `ca6e791`. PR #57 and llama.cpp have no standalone baseline for this
fixture. Each input row selects eight of 32 Q8_0 matrices with K = 512
and N = 1024. The selected graph fuses gather and matmul. The grouped
API quantizes to Q8_1 and reorders work by matrix. The fixture makes both
quantizers exact and checks every output during warmup.

The first three times include host inputs and host results. Selected
and Grouped upload weights on each call. Resident reuses the packed bank.
Each value is a median of five runs with rotating order after one warmup.
The last three columns measure individual kernels in a separate Nsight
Systems run. They exclude transfers and quantization.

| Rows | Selected ms | Grouped ms | Resident ms | Selected kernel ms | Grouped kernel ms | Routes ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2.9791 | 1.6308 | 0.4302 | 1.2633 | 0.0211 | 0.0022 |
| 512 | 9.2273 | 2.7542 | 1.4736 | 5.0400 | 0.0644 | 0.0053 |
| 1024 | 14.8787 | 11.3338 | 10.1611 | 10.0764 | 0.0869 | 0.0094 |
| 2048 | 28.4321 | 21.2516 | 19.8077 | 20.1478 | 0.1693 | 0.0095 |
| 4096 | 56.4286 | 41.1086 | 40.0856 | 40.2905 | 0.3306 | 0.0100 |

At 4096 rows, grouping cuts wall time by 27% with uploads and 29% with
resident weights. The product alone takes 0.33 ms. Returning 128 MiB of
F32 results and other costs outside the product limit end-to-end gains.
Granite keeps these intermediates on the GPU.

Run from the repository root on Linux with CUDA and Nsight Systems.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped
d=$(mktemp -d)
target/release/examples/grouped > "$d/grouped.csv"
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  -o "$d/grouped" target/release/examples/grouped
python3 benchmarks/performance/grouped.py "$d" --trace "$d/grouped.sqlite"
```

Omit `--trace` to summarize a directory with an existing `kernels.csv`.

## Grouped GEMM followed by reduction

[PR #59 timings](history/grouped-pr59/pipeline.csv) and
[Nsight Systems copies](history/grouped-pr59/copies.csv) were collected
on black at `bb005cf` using the same fixture as PR #58. Both paths
keep the 17 MiB bank resident, upload F32 inputs and group IDs, run
grouped GEMM, sum the eight selections on the GPU and return one
1024-element F32 row per input. All outputs matched exactly.

- **Host** uses the PR #58 host API and uploads the intermediate for reduction.
- **Device** passes a graph buffer directly to the same CUDA reduction.

PR #58 recorded the product alone (40.0856 ms at 4096 rows with resident
weights). It had no reduction timings. Both pipeline paths ran in one
PR #59 binary with alternating execution order. Times include the final
download and synchronization. The table shows medians of five runs per
path after one warmup. A separate trace verifies host-to-device (H2D)
and device-to-host (D2H) bytes for each invocation.

| Rows | Host ms | Device ms | Speedup | Host H2D / D2H MiB | Device H2D / D2H MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.8281 | 0.1385 | 5.98× | 4.254 / 4.5 | 0.254 / 0.5 |
| 512 | 2.7437 | 0.3918 | 7.00× | 17.016 / 18 | 1.016 / 2 |
| 1024 | 12.6534 | 0.6764 | 18.71× | 34.031 / 36 | 2.031 / 4 |
| 2048 | 25.8945 | 1.2778 | 20.26× | 68.062 / 72 | 4.062 / 8 |
| 4096 | 54.4153 | 2.4741 | 21.99× | 136.125 / 144 | 8.125 / 16 |

At 4096 rows the intermediate occupies 128 MiB. Avoiding both copies
saves 256 MiB per invocation, reducing total transfers by 91.4%.
The speedup applies to this pipeline. The GEMM kernel is unchanged.

Run from the repository root on Linux with CUDA and Nsight Systems.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_pipeline
d=$(mktemp -d)
p=target/release/examples/grouped_pipeline
"$p" > "$d/pipeline.csv"
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  -o "$d/pipeline" "$p"
python3 -B benchmarks/performance/grouped_pipeline.py "$d" --trace "$d/pipeline.sqlite"
```

Omit `--trace` to summarize the saved samples with their existing
`copies.csv`. The script checks all 241 copy events including warmups
and the initial weight upload, then excludes setup from the table.

## Resident grouped inputs and IDs

[PR #60 timings](history/grouped-pr60/pipeline.csv) at `d31a3e3` on black
use the same grouped product and CUDA reduction as the
[PR #59 device path](history/grouped-pr59/pipeline.csv). Both keep
weights and intermediate outputs on the GPU and download the final
F32 sum. PR #60 uploads the input rows and IDs once per shape before
timing. Every invocation still quantizes the input, validates IDs,
builds routes and runs both operations. This measures reuse or inputs
from an upstream GPU operation. A fresh host input still costs an upload.

The comparisons below use the saved PR #59 timings and the median of five
PR #60 runs after one warmup. A separate untimed reference call per
shape checked every result against the PR #59 API. All outputs matched.
The [Nsight Systems trace events](history/grouped-pr60/copies.csv)
include setup, reference and warmup. The table counts only transfers
per timed invocation, including the four-byte status read at finish.

| Rows | #59 ms | #60 ms | Time saved | #59 H2D bytes | #60 H2D bytes | #59 D2H bytes | #60 D2H bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.1385 | 0.1056 | 23.75% | 266,240 | 0 | 524,288 | 524,292 |
| 512 | 0.3918 | 0.3095 | 21.00% | 1,064,960 | 0 | 2,097,152 | 2,097,156 |
| 1024 | 0.6764 | 0.4998 | 26.11% | 2,129,920 | 0 | 4,194,304 | 4,194,308 |
| 2048 | 1.2778 | 0.9740 | 23.78% | 4,259,840 | 0 | 8,388,608 | 8,388,612 |
| 4096 | 2.4741 | 1.9187 | 22.45% | 8,519,680 | 0 | 16,777,216 | 16,777,220 |

At 4096 rows, eliminating 8.125 MiB of uploads reduced total transfer
volume by 33.68%. The 16 MiB final result accounts for nearly all
remaining traffic. For 1024, 2048 and 4096 rows the first timed calls
took 1.237, 2.091 and 4.184 ms respectively. Those samples remain in
the data. The median improvement describes repeated use.

Reproduce the comparison from the repository root on Linux with CUDA
and Nsight Systems. Omit `--trace` to use an existing `copies.csv`.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_pipeline
d=$(mktemp -d)
p=target/release/examples/grouped_pipeline
"$p" --resident-inputs > "$d/pipeline.csv"
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  -o "$d/pipeline" "$p" --resident-inputs
python3 -B benchmarks/performance/grouped_pipeline.py "$d" \
  --baseline benchmarks/performance/history/grouped-pr59 --trace "$d/pipeline.sqlite"
```

## Multi-stage grouped GEMM

[PR #61 timings](history/grouped-pr61/chain.csv) on black at `76e6821`
compare two ways of running the same chain on an RTX 4070 Ti SUPER.
The first product selects eight of 32 matrices per input row. Each
later product reuses those IDs and processes one matrix per selection.
The chain alternates 512 × 1024 and 1024 × 512 Q8_0 banks, quantizing
F32 input to Q8_1 at each stage. Both paths preload the banks, initial
input and IDs. Each returns the complete F32 output of shape
`[rows, 8, 512]`. PR #60 reduced selections before download, so its
timings cover a different workload.

- **Host** downloads each product and checks the ID status. It uploads
  the intermediate again for the next CUDA product.
- **Device** queues all products on one stream, downloads only the
  final result and checks one shared ID status.

Times are medians of five runs per path after one warmup, with order
alternating after each pair. Timing includes final download and finish.
All outputs matched exactly. The [Nsight Systems copies](history/grouped-pr61/copies.csv)
come from a separate run. The script checks all 1,362 events including
setup and warmups. The table reports transfers per invocation rounded
to whole MiB, including four status bytes per finish.

| Rows | Stages | Host ms | Device ms | Speedup | Host H2D / D2H MiB | Device H2D / D2H MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 1.010 | 0.296 | 3.42× | 4 / 6 | 0 / 2 |
| 128 | 4 | 2.262 | 0.372 | 6.07× | 10 / 12 | 0 / 2 |
| 128 | 8 | 4.722 | 0.528 | 8.94× | 22 / 24 | 0 / 2 |
| 512 | 2 | 3.444 | 0.936 | 3.68× | 16 / 24 | 0 / 8 |
| 512 | 4 | 7.774 | 1.147 | 6.78× | 40 / 48 | 0 / 8 |
| 512 | 8 | 16.798 | 1.659 | 10.13× | 88 / 96 | 0 / 8 |
| 1024 | 2 | 15.994 | 2.177 | 7.35× | 32 / 48 | 0 / 16 |
| 1024 | 4 | 31.399 | 2.456 | 12.78× | 80 / 96 | 0 / 16 |
| 1024 | 8 | 64.604 | 3.113 | 20.75× | 176 / 192 | 0 / 16 |
| 2048 | 2 | 36.985 | 10.119 | 3.66× | 64 / 96 | 0 / 32 |
| 2048 | 4 | 78.688 | 10.595 | 7.43× | 160 / 192 | 0 / 32 |
| 2048 | 8 | 158.929 | 11.563 | 13.75× | 352 / 384 | 0 / 32 |
| 4096 | 2 | 74.076 | 22.087 | 3.35× | 128 / 192 | 0 / 64 |
| 4096 | 4 | 157.631 | 23.181 | 6.80× | 320 / 384 | 0 / 64 |
| 4096 | 8 | 326.433 | 25.939 | 12.58× | 704 / 768 | 0 / 64 |

At 4096 rows and eight stages the seven intermediates total 704 MiB.
Eliminating their round trips saves 1,408 MiB plus 28 status bytes
per call. The remaining 64 MiB output and four-byte status are the
same size for every tested depth at 4096 rows. Speedups include the
cost of host allocation and synchronization at stage boundaries.

Run from the repository root on Linux with CUDA and Nsight Systems.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
d=$(mktemp -d)
p=target/release/examples/grouped_chain
"$p" > "$d/chain.csv"
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  -o "$d/chain" "$p"
python3 -B benchmarks/performance/grouped_chain.py "$d" --trace "$d/chain.sqlite"
```

Omit `--trace` to summarize an existing directory with `copies.csv`.

## Summing grouped chain outputs on the GPU

[PR #62 timings](history/grouped-pr62/chain.csv) at `e372736` on black
use the same 32 groups, eight selections, resident inputs, weights and
IDs as [PR #61](history/grouped-pr61/chain.csv). The baseline is the
saved GPU chain that returns all eight vectors per input. PR #62
adds a CUDA sum over selections and returns one 512-element F32
vector per input. Use this comparison for callers that need the sum.
The baseline excludes any subsequent CPU reduction.

Times are medians of five runs after one warmup on the RTX 4070 Ti
SUPER. Timing includes the chain, any GPU reduction, download and
finish. In a separate correctness run all 15 outputs matched an
ordered CPU sum of the full chain output exactly.

The [Nsight Systems copies](history/grouped-pr62/copies.csv) show zero
host-to-device bytes per invocation after setup. Device-to-host totals
below include the same four-byte ID status in each path and are rounded
to two decimals. The trace contains 90 reduction kernels for 90 calls
including warmups. No full selection tensor crossed to the host.

| Rows | Stages | #61 ms | #62 ms | Speedup | #61 D2H MiB | #62 D2H MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.296 | 0.112 | 2.65× | 2.00 | 0.25 |
| 128 | 4 | 0.372 | 0.182 | 2.05× | 2.00 | 0.25 |
| 128 | 8 | 0.528 | 0.331 | 1.59× | 2.00 | 0.25 |
| 512 | 2 | 0.936 | 0.813 | 1.15× | 8.00 | 1.00 |
| 512 | 4 | 1.147 | 1.031 | 1.11× | 8.00 | 1.00 |
| 512 | 8 | 1.659 | 1.468 | 1.13× | 8.00 | 1.00 |
| 1024 | 2 | 2.177 | 1.414 | 1.54× | 16.00 | 2.00 |
| 1024 | 4 | 2.456 | 1.747 | 1.41× | 16.00 | 2.00 |
| 1024 | 8 | 3.113 | 2.391 | 1.30× | 16.00 | 2.00 |
| 2048 | 2 | 10.119 | 2.778 | 3.64× | 32.00 | 4.00 |
| 2048 | 4 | 10.595 | 3.974 | 2.67× | 32.00 | 4.00 |
| 2048 | 8 | 11.563 | 4.699 | 2.46× | 32.00 | 4.00 |
| 4096 | 2 | 22.087 | 5.295 | 4.17× | 64.00 | 8.00 |
| 4096 | 4 | 23.181 | 7.713 | 3.01× | 64.00 | 8.00 |
| 4096 | 8 | 25.939 | 10.267 | 2.53× | 64.00 | 8.00 |

For 4096 rows, each depth saves 56 MiB per call. Returning one sum
cuts the output payload by 87.5%. The full selection tensor still
occupies device memory during reduction. The speedup measures the
whole pipeline and varies with depth and transfer size.

Run from the repository root on Linux with CUDA and Nsight Systems.
The verification command downloads the full tensor separately.
Only the sum mode is timed and traced.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
d=$(mktemp -d)
p=target/release/examples/grouped_chain
"$p" --check-sum
"$p" --sum > "$d/chain.csv"
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  -o "$d/chain" "$p" --sum
python3 -B benchmarks/performance/grouped_chain.py "$d" \
  --baseline benchmarks/performance/history/grouped-pr61 --trace "$d/chain.sqlite"
```

Omit `--trace` to compare an existing directory containing `copies.csv`.

## Fused grouped chain sums

[PR #63](history/grouped-pr63/metadata.json) on black uses the same
eight selections as [PR #62](history/grouped-pr62/chain.csv).
Times are medians of five unprofiled runs after one warmup. The
[full measurements](history/grouped-pr63/chain.csv) include the final
copy and ID status. Both implementations download 8 MiB plus four
bytes at 4096 rows. PR #63 releases each intermediate after packing
and accumulates the final GEMM directly into the reduced output.

The original PR #62 trace lacked allocation events. We kept its saved
wall times and profiled the original executable separately for memory.
Peaks are maximum live bytes in the CUDA stream pool during each
measured call, including both resident banks, input, IDs, status and
workspace. Driver allocations, pool reserves and initial weight packing
are excluded. See the [ordered](history/grouped-pr63/peak62.csv) and
[fused](history/grouped-pr63/peak63.csv) samples.

| Rows | Stages | #62 ms | #63 ms | Time change | #62 peak MiB | #63 peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.112 | 0.118 | +5.64% | 41.42 | 39.38 |
| 128 | 4 | 0.182 | 0.196 | +8.03% | 41.42 | 39.38 |
| 128 | 8 | 0.331 | 0.356 | +7.30% | 41.42 | 39.38 |
| 512 | 2 | 0.813 | 0.867 | +6.67% | 63.57 | 55.52 |
| 512 | 4 | 1.031 | 1.108 | +7.52% | 63.57 | 55.52 |
| 512 | 8 | 1.468 | 1.576 | +7.37% | 63.57 | 55.52 |
| 1024 | 2 | 1.414 | 0.951 | -32.74% | 93.10 | 77.03 |
| 1024 | 4 | 1.747 | 1.309 | -25.06% | 93.10 | 77.03 |
| 1024 | 8 | 2.391 | 2.011 | -15.89% | 93.10 | 77.03 |
| 2048 | 2 | 2.778 | 2.391 | -13.93% | 152.21 | 120.06 |
| 2048 | 4 | 3.974 | 2.496 | -37.20% | 152.21 | 120.06 |
| 2048 | 8 | 4.699 | 3.841 | -18.25% | 152.21 | 120.06 |
| 4096 | 2 | 5.295 | 4.334 | -18.15% | 270.41 | 206.13 |
| 4096 | 4 | 7.713 | 4.469 | -42.06% | 270.41 | 206.13 |
| 4096 | 8 | 10.267 | 7.168 | -30.19% | 270.41 | 206.13 |

Peak usage fell in every case. The 4096-row peak now occurs while
packing the 128 MiB preceding output. The final 64 MiB expanded tensor
is gone. Small cases (128 and 512 rows) took 5.6–8.1% longer, so
fusion is a memory and latency tradeoff. The [correctness run](history/grouped-pr63/verify.log)
found a maximum absolute difference of 0.00001526 against ordered CPU
sums. F32 atomic addition order may vary.

[Nsight Compute counters](history/grouped-pr63/traffic.csv) for the last
product and sum at 4096 rows and eight stages show 164.30 MiB of DRAM
reads plus writes across the two original kernels and 62.86 MiB for
the fused kernel. L2 sectors went from 22,442,383 to 21,941,535.
These isolated kernel counters exclude the fused accumulator memset
and use profiler cache control. They are not whole-pipeline traffic.

To reproduce, run the following in each revision on Linux with CUDA.
Set `tag` to 62 or 63 and use an absolute output directory `d` shared
between the checkouts. Use the saved PR #62 times for comparison.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-memory-usage=true \
  --export=sqlite -o "$d/mem$tag" "$p" --sum
skip=508
count=2
if [ "$tag" = 63 ]; then
  skip=419
  count=1
  "$p" --check-sum
  "$p" --sum > "$d/chain.csv"
fi
ncu --kernel-name 'regex:^(q81_grouped|q81_grouped_sum|reduce_sum)$' \
  --launch-skip "$skip" --launch-count "$count" \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors.sum \
  -o "$d/traffic$tag" "$p" --sum
```

Run the comparison from PR #63. Omit `--traces` to read saved CSVs.

```sh
python3 -B benchmarks/performance/grouped_fusion.py "$d" \
  --baseline benchmarks/performance/history/grouped-pr62 \
  --traces "$d/mem62.sqlite" "$d/mem63.sqlite"
```

## Automatic grouped sums

[PR #64 samples](history/grouped-pr64/chain.csv) at `bd649f8` on black
compare the same 32-group, eight-selection chain with the saved
[ordered #62](history/grouped-pr62/chain.csv) and
[fused #63](history/grouped-pr63/chain.csv) samples. Each time is a
median of five runs after one warmup including the final download.
Negative percentages mean less time. There is no standalone llama.cpp
control for this fixture.

The threshold is 1024 original rows, the first tested size where #63
won across all depths. The [dispatch trace](history/grouped-pr64/dispatch.csv)
checks the actual launch order in a separate Nsight Systems run.
Every invocation prepares a single route table reused across stages.
The intermediate packer loads four adjacent values per lane. These
changes also contribute to the comparison. [Validation](history/grouped-pr64/verify.log)
found exact short sums and a maximum absolute error of 0.00001526 for
the fused path. Both download only sums and the four-byte status.

| Rows | Stages | Reduction | #62 ms | #63 ms | #64 ms | vs #62 | vs #63 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | ordered | 0.112 | 0.118 | 0.108 | -3.18% | -8.35% |
| 128 | 4 | ordered | 0.182 | 0.196 | 0.164 | -9.87% | -16.57% |
| 128 | 8 | ordered | 0.331 | 0.356 | 0.284 | -14.25% | -20.08% |
| 512 | 2 | ordered | 0.813 | 0.867 | 0.817 | +0.56% | -5.72% |
| 512 | 4 | ordered | 1.031 | 1.108 | 0.987 | -4.23% | -10.93% |
| 512 | 8 | ordered | 1.468 | 1.576 | 1.329 | -9.46% | -15.67% |
| 1024 | 2 | fused | 1.414 | 0.951 | 0.868 | -38.60% | -8.71% |
| 1024 | 4 | fused | 1.747 | 1.309 | 1.121 | -35.86% | -14.42% |
| 1024 | 8 | fused | 2.391 | 2.011 | 1.603 | -32.99% | -20.33% |
| 2048 | 2 | fused | 2.778 | 2.391 | 2.272 | -18.21% | -4.97% |
| 2048 | 4 | fused | 3.974 | 2.496 | 2.200 | -44.63% | -11.84% |
| 2048 | 8 | fused | 4.699 | 3.841 | 2.669 | -43.20% | -30.52% |
| 4096 | 2 | fused | 5.295 | 4.334 | 3.990 | -24.65% | -7.94% |
| 4096 | 4 | fused | 7.713 | 4.469 | 5.072 | -34.25% | +13.48% |
| 4096 | 8 | fused | 10.267 | 7.168 | 6.639 | -35.34% | -7.38% |

All six short cases improved over #63. At 512 rows and two stages
the median was 0.56% above #62. The 4096-row four-stage case took
13.48% longer than #63. In separate traces the median GPU interval
from the first quantizer to the final sum fell from 2.57 to 2.14 ms.
The traces used different allocation tracing settings and do not
identify the cause of the wall-time regression.

Run on Linux with CUDA and Nsight Systems. To read saved CSVs, omit
`--trace` and pass the history directory for PR #64.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
d=$(mktemp -d)
p=target/release/examples/grouped_chain
"$p" --check-sum
"$p" --sum > "$d/chain.csv"
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  -o "$d/auto" "$p" --sum
python3 -B benchmarks/performance/grouped_auto.py "$d" --trace "$d/auto.sqlite"
```

## Grouped GEMM workspace reuse

PR #65 adds an optional stream-local workspace for repeated summed chains.
On black, 4096 rows and four stages took 2.817 ms, down 44.46% from #64
and 36.97% from #63. The workspace holds 128 MiB of intermediate F32
products and 36 MiB of packed activations at this size. Drop it when
memory is needed elsewhere. CUDA pool settings stay unchanged.

### Where the time went

The saved #64 trace shows a 0.433 ms shorter GPU interval than #63.
The CPU spent an extra 1.105 ms in the stream synchronization following
the 8 MiB result copy. That explains the direction and approximate size
of the 13.48% regression. The driver spent this time after the GPU
finished copying. The final four-byte ID check follows this synchronization.

| Run | GPU ms | Copy ms | Sync ms | Tail ms | Allocations | Pool MiB before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 63 | 2.570 | 0.603 | 1.160 | 1.235 | 12 | 224 → 128 |
| 64 | 2.137 | 0.631 | 2.265 | 2.347 | 9 | unavailable |
| transient | 2.192 | 0.626 | 2.405 | 2.486 | 9 | 256 → 96 |
| workspace | 2.127 | 0.617 | 0.001 | 0.075 | 3 | 224 → 224 |

Nsight Systems medians cover five calls at 4096 rows and four stages.
GPU spans the first quantizer through the final sum. Copy measures the
GPU transfer. Tail runs from copy completion to the return of
`cuStreamSynchronize` and includes Sync. Medians are independent.

The #64 trace omitted pool events. To isolate pool trimming, both #65
runs used the same executable and memory tracing. With transient scratch,
the pool released 160 MiB during synchronization. With reuse, the pool
kept its size and the 2.405 ms wait fell to about 1 µs. Both runs used
the same kernel sequence and pageable host output. The 160 MiB figure
applies to the control run only. The saved #63 trace shows a 96 MiB trim.

### Pipeline time

The [saved samples](history/grouped-pr65/chain.csv) use one warmup and five timed
calls per shape without profiling. Each time includes the final host
copy and ID check. The workspace is allocated during warmup and reused
across depths at each row count. The comparison uses saved #63 and #64
medians. Transfer volumes are identical. The only increase over #64 was
128 rows and two stages, up 2.45% (about 3 µs).

| Rows | Stages | #63 ms | #64 ms | #65 ms | vs #63 | vs #64 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.118 | 0.108 | 0.111 | -6.11% | +2.45% |
| 128 | 4 | 0.196 | 0.164 | 0.160 | -18.68% | -2.53% |
| 128 | 8 | 0.356 | 0.284 | 0.274 | -22.95% | -3.58% |
| 512 | 2 | 0.867 | 0.817 | 0.352 | -59.37% | -56.90% |
| 512 | 4 | 1.108 | 0.987 | 0.520 | -53.11% | -47.35% |
| 512 | 8 | 1.576 | 1.329 | 0.846 | -46.30% | -36.32% |
| 1024 | 2 | 0.951 | 0.868 | 0.494 | -48.08% | -43.12% |
| 1024 | 4 | 1.309 | 1.121 | 0.737 | -43.68% | -34.19% |
| 1024 | 8 | 2.011 | 1.603 | 1.220 | -39.32% | -23.84% |
| 2048 | 2 | 2.391 | 2.272 | 0.916 | -61.68% | -59.68% |
| 2048 | 4 | 2.496 | 2.200 | 1.419 | -43.15% | -35.51% |
| 2048 | 8 | 3.841 | 2.669 | 2.439 | -36.51% | -8.62% |
| 4096 | 2 | 4.334 | 3.990 | 1.765 | -59.28% | -55.77% |
| 4096 | 4 | 4.469 | 5.072 | 2.817 | -36.97% | -44.46% |
| 4096 | 8 | 7.168 | 6.639 | 4.994 | -30.32% | -24.77% |

Run on black with the same release build as above. The two historical
SQLite exports come from the #63 and #64 profile archives. To read the
saved comparison directly, run `python3 -B benchmarks/performance/grouped_workspace.py benchmarks/performance/history/grouped-pr65`.

```sh
d=$(mktemp -d)
p=target/release/examples/grouped_chain
"$p" --check-sum > "$d/verify.log"
"$p" --sum > "$d/chain.csv"
for mode in transient-sum sum; do
  nsys profile --cuda-memory-usage=true --sample=none --cpuctxsw=none \
    --trace=cuda --export=sqlite -o "$d/$mode" "$p" --"$mode"
done
python3 -B benchmarks/performance/grouped_auto.py "$d" --trace "$d/sum.sqlite"
python3 -B benchmarks/performance/grouped_workspace.py "$d" --traces \
  mem63.sqlite auto64.sqlite "$d/transient-sum.sqlite" "$d/sum.sqlite"
```

## Grouped GEMM with borrowed outputs

PR #66 reuses the first quantizer's storage, the routing table and the final
output. The ordered reduction below 1024 rows also reuses the intermediate
product for its expanded rows. Callers can borrow the result until the next
workspace use or request an independent result through the existing API.

On black, Nsight Systems recorded zero GPU allocations in all 75 measured
calls after warmup. The 4096-row four-stage median fell by 0.88%. Across
15 cases, 14 medians fell and one rose by 1.42% (128 rows, four stages).
Small timing differences may reflect run-to-run variation.

| Rows | Stages | #65 ms | #66 ms | Change | Allocations | Peak MiB | Retained MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.111 | 0.103 | -7.03% | 4 → 0 | 41.63 → 39.67 | 5.12 → 5.42 |
| 128 | 4 | 0.160 | 0.162 | +1.42% | 4 → 0 | 41.63 → 39.67 | 5.12 → 5.42 |
| 128 | 8 | 0.274 | 0.270 | -1.55% | 4 → 0 | 41.63 → 39.67 | 5.12 → 5.42 |
| 512 | 2 | 0.352 | 0.339 | -3.86% | 4 → 0 | 64.52 → 56.57 | 20.50 → 21.56 |
| 512 | 4 | 0.520 | 0.503 | -3.10% | 4 → 0 | 64.52 → 56.57 | 20.50 → 21.56 |
| 512 | 8 | 0.846 | 0.833 | -1.62% | 4 → 0 | 64.52 → 56.57 | 20.50 → 21.56 |
| 1024 | 2 | 0.494 | 0.481 | -2.49% | 3 → 0 | 79.10 → 79.10 | 41.00 → 43.07 |
| 1024 | 4 | 0.737 | 0.723 | -1.90% | 3 → 0 | 79.10 → 79.10 | 41.00 → 43.07 |
| 1024 | 8 | 1.220 | 1.210 | -0.84% | 3 → 0 | 79.10 → 79.10 | 41.00 → 43.07 |
| 2048 | 2 | 0.916 | 0.899 | -1.91% | 3 → 0 | 124.21 → 124.21 | 82.00 → 86.14 |
| 2048 | 4 | 1.419 | 1.409 | -0.73% | 3 → 0 | 124.21 → 124.21 | 82.00 → 86.14 |
| 2048 | 8 | 2.439 | 2.429 | -0.40% | 3 → 0 | 124.21 → 124.21 | 82.00 → 86.14 |
| 4096 | 2 | 1.765 | 1.711 | -3.07% | 3 → 0 | 214.41 → 214.41 | 164.00 → 172.29 |
| 4096 | 4 | 2.817 | 2.792 | -0.88% | 3 → 0 | 214.41 → 214.41 | 164.00 → 172.29 |
| 4096 | 8 | 4.994 | 4.919 | -1.51% | 3 → 0 | 214.41 → 214.41 | 164.00 → 172.29 |

The last three columns compare #65 → #66. Peak is the maximum live CUDA
pool allocation total during a measured call, including weights, inputs,
IDs and status. It excludes unused pool reservations and driver overhead.
Retained counts only workspace buffers between calls. At 4096 rows,
keeping the 8 MiB output and 0.29 MiB routing table increases retained
bytes while peak usage stays flat. Short chains with ordered reduction
need less peak memory because the final expanded rows reuse scratch.

The [saved timings](history/grouped-pr66/chain.csv) use one warmup and
five unprofiled calls per shape, including output download and ID check.
The [memory samples](history/grouped-pr66/memory66.csv) come from a
separate profile. Both versions use the same kernels and transfer volumes.
The comparison uses the saved #65 timings and the SQLite export of its
`sum.nsys-rep`. No baseline rerun is needed.

```sh
python3 -B benchmarks/performance/grouped_replay.py benchmarks/performance/history/grouped-pr66
```

To reproduce on Linux with CUDA, supply the archived #65 trace as
`sum65.sqlite` and use the #66 revision in the saved metadata.

```sh
cargo build --release --locked -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
d=$(mktemp -d)
"$p" --check-sum > "$d/verify.log"
"$p" --sum > "$d/chain.csv"
nsys profile --cuda-memory-usage=true --sample=none --cpuctxsw=none \
  --trace=cuda --export=sqlite -o "$d/sum" "$p" --sum
python3 -B benchmarks/performance/grouped_auto.py "$d" --trace "$d/sum.sqlite"
python3 -B benchmarks/performance/grouped_replay.py "$d" --traces sum65.sqlite "$d/sum.sqlite"
```

## Grouped GEMM with CUDA Graphs

PR #67 captures the complete summed chain, including input quantization,
ID checks, route preparation, intermediate packing, GEMMs and reduction.
The final host copy and status check remain outside the graph. Each
replay submits one CUDA graph launch. The benchmark keeps input and
IDs resident as in #66.

On black, 14 of 15 replay medians fell. The largest reduction was 6.29%
at 128 rows and four stages. At 128 rows and two stages the median rose
0.21%. Small differences can reflect run-to-run variation. At 4096 rows
and four stages the saving was about 45 µs per call. Charging all 2.143 ms
of setup against that saving gives roughly 49 calls to recover setup.
This estimate assumes a warm #66 baseline and ignores timing variation.

| Rows | Stages | #66 ms | #67 ms | Change | Setup ms | First ms | Peak MiB | Held MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.103 | 0.103 | +0.21% | 0.160 | 0.117 | 39.67 → 39.67 | 5.42 → 5.42 |
| 128 | 4 | 0.162 | 0.152 | -6.29% | 0.145 | 0.155 | 39.67 → 39.67 | 5.42 → 5.42 |
| 128 | 8 | 0.270 | 0.258 | -4.29% | 0.258 | 0.261 | 39.67 → 39.67 | 5.42 → 5.42 |
| 512 | 2 | 0.339 | 0.332 | -2.03% | 0.253 | 0.328 | 56.57 → 56.57 | 21.56 → 21.56 |
| 512 | 4 | 0.503 | 0.490 | -2.78% | 0.373 | 0.493 | 56.57 → 56.57 | 21.56 → 21.56 |
| 512 | 8 | 0.833 | 0.817 | -1.90% | 0.710 | 0.819 | 56.57 → 56.57 | 21.56 → 21.56 |
| 1024 | 2 | 0.481 | 0.472 | -2.04% | 0.833 | 0.480 | 79.10 → 79.10 | 43.07 → 43.07 |
| 1024 | 4 | 0.723 | 0.706 | -2.45% | 0.526 | 0.716 | 79.10 → 79.10 | 43.07 → 43.07 |
| 1024 | 8 | 1.210 | 1.185 | -2.08% | 1.014 | 1.191 | 79.10 → 79.10 | 43.07 → 43.07 |
| 2048 | 2 | 0.899 | 0.869 | -3.36% | 1.091 | 0.881 | 124.21 → 124.21 | 86.14 → 86.14 |
| 2048 | 4 | 1.409 | 1.377 | -2.25% | 1.062 | 1.385 | 124.21 → 124.21 | 86.14 → 86.14 |
| 2048 | 8 | 2.429 | 2.391 | -1.56% | 2.073 | 2.390 | 124.21 → 124.21 | 86.14 → 86.14 |
| 4096 | 2 | 1.711 | 1.671 | -2.31% | 1.098 | 1.681 | 214.41 → 214.41 | 172.29 → 172.29 |
| 4096 | 4 | 2.792 | 2.748 | -1.60% | 2.143 | 2.750 | 214.41 → 214.41 | 172.29 → 172.29 |
| 4096 | 8 | 4.919 | 4.908 | -0.22% | 4.318 | 4.925 | 214.41 → 214.41 | 172.29 → 172.29 |

The last two columns show #66 → #67. Peak counts live CUDA pool bytes
during replay. Held counts workspace storage between calls. Neither
includes graph metadata or other CUDA driver overhead. Both metrics
were unchanged. The [Nsight Systems launch records](history/grouped-pr67/launches.csv)
cover 15 graphs, each launched six times with the same kernel nodes.
No measured replay allocated GPU buffers.

Setup includes one direct run, a four-byte ID check, capture and
instantiation. The workspace persists across depths for each row count.
First measures the initial graph launch with download and status check.
Both columns are single observations. The [replay timings](history/grouped-pr67/chain.csv)
are five subsequent calls per case without profiling. The comparison
uses saved #66 medians and memory samples. Rebuild the table with
`python3 -B benchmarks/performance/grouped_graph.py benchmarks/performance/history/grouped-pr67`.

To collect a new run on Linux with CUDA and Nsight Systems, use the
following commands. Node tracing verifies every kernel against its
graph launch. The replay transfer table excludes the setup status copy.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
d=$(mktemp -d)
"$p" --check-graph > "$d/verify.log"
"$p" --graph > "$d/chain.csv" 2> "$d/setup.csv"
nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
  --cpuctxsw=none --trace=cuda --export=sqlite -o "$d/graph" "$p" --graph
python3 -B benchmarks/performance/grouped_graph.py "$d" --trace "$d/graph.sqlite"
```

## Grouped graph shape cache

PR #68 adds an optional LRU cache per grouped pipeline. On black, each
depth used a separate cache. A cycle visits 128, 512, 1024, 2048 and
4096 rows in that order. We excluded the first cycle and report
medians of five more cycles. All times include the final output download
and ID check. Input generation and CPU validation are outside the timer.

### Changing shapes with fresh input

Both refresh runs upload the same F32 inputs and IDs on every visit.
Capacity one evicts the previous shape and captures again each time.
Capacity five updates existing buffers after the first cycle. Times
include eviction, uploads, setup when needed, lookup and execution.
The change column compares these two capacity settings. Resident
measures lookup and execution with the last inputs already on the GPU.

| Stages | Resident ms | Refresh 1 ms | Refresh 5 ms | Refresh change |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3.496 | 12.658 | 4.734 | -62.60% |
| 4 | 5.562 | 16.513 | 6.655 | -59.70% |
| 8 | 9.618 | 23.892 | 10.545 | -55.86% |

For four stages, retaining five shapes saved 59.70% per cycle with
fresh input. This includes avoided allocation and eviction costs.
The 128-row visit immediately follows 4096 rows, so capacity one also
releases the largest entry there.

### Comparison with saved #67 data

#67 replayed one shape repeatedly. The Hit column measures resident
replay while switching shapes on every call. Both exclude setup and
input uploads. At 128 rows, switching increased elapsed time by
12.84–25.34%. The saved baseline did not alternate shapes, so this
comparison cannot isolate lookup overhead. At 512 rows and above,
changes ranged from −0.89% to +2.24%.

| Rows | Stages | #67 ms | Hit ms | Change | Peak MiB | Refresh 1 ms | Refresh 5 ms | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.103 | 0.129 | +25.34% | 39.67 → 377.96 | 2.659 | 0.161 | -93.94% |
| 512 | 2 | 0.332 | 0.329 | -0.72% | 56.57 → 377.96 | 0.797 | 0.416 | -47.81% |
| 1024 | 2 | 0.472 | 0.482 | +2.24% | 79.10 → 377.96 | 1.557 | 0.649 | -58.30% |
| 2048 | 2 | 0.869 | 0.873 | +0.55% | 124.21 → 377.96 | 2.377 | 1.202 | -49.43% |
| 4096 | 2 | 1.671 | 1.683 | +0.70% | 214.41 → 377.96 | 5.247 | 2.315 | -55.87% |
| 128 | 4 | 0.152 | 0.179 | +17.87% | 39.67 → 377.96 | 2.767 | 0.216 | -92.21% |
| 512 | 4 | 0.490 | 0.485 | -0.89% | 56.57 → 377.96 | 1.020 | 0.573 | -43.83% |
| 1024 | 4 | 0.706 | 0.718 | +1.76% | 79.10 → 377.96 | 2.013 | 0.870 | -56.80% |
| 2048 | 4 | 1.377 | 1.384 | +0.50% | 124.21 → 377.96 | 3.364 | 1.680 | -50.05% |
| 4096 | 4 | 2.748 | 2.796 | +1.77% | 214.41 → 377.96 | 7.354 | 3.320 | -54.85% |
| 128 | 8 | 0.258 | 0.291 | +12.84% | 39.67 → 377.96 | 2.834 | 0.314 | -88.92% |
| 512 | 8 | 0.817 | 0.813 | -0.48% | 56.57 → 377.96 | 1.577 | 0.878 | -44.31% |
| 1024 | 8 | 1.185 | 1.186 | +0.06% | 79.10 → 377.96 | 2.840 | 1.329 | -53.20% |
| 2048 | 8 | 2.391 | 2.398 | +0.29% | 124.21 → 377.96 | 5.235 | 2.620 | -49.94% |
| 4096 | 8 | 4.908 | 4.928 | +0.40% | 214.41 → 377.96 | 11.374 | 5.389 | -52.62% |

Peak compares live CUDA pool bytes during replay for #67 and the
five-entry cache. Five entries retain 343.96 MiB including input,
IDs, scratch and outputs. With 34 MiB of shared banks and the status
word, peak usage rises from the largest #67 case of 214.41 MiB to
377.96 MiB. Driver metadata and unused pool reservations are excluded.
A count limit does not guarantee a byte budget.

Nsight Systems recorded 15 captures and 90 launches. The [replay trace](history/grouped-pr68/trace.csv)
matches each shape to the original graph nodes after switching.
All 75 warm hits had zero GPU allocations and zero input transfers.
The [raw samples](history/grouped-pr68/cache.csv) include cold preparation
and the first launch separately. The CPU reference check covers every
shape on its first visit and again after switching.

Run `python3 -B benchmarks/performance/grouped_cache.py benchmarks/performance/history/grouped-pr68`
to read the saved comparison. To collect a new run on Linux with CUDA,
use the control revision in the metadata or later.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
d=$(mktemp -d)
"$p" --check-cache > "$d/verify.log"
"$p" --cache > "$d/cache.csv"
"$p" --refresh-one > "$d/one.csv"
"$p" --refresh-five > "$d/five.csv"
nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
  --cpuctxsw=none --trace=cuda --export=sqlite -o "$d/cache" "$p" --cache
python3 -B benchmarks/performance/grouped_cache.py "$d" --trace "$d/cache.sqlite"
```

## Shared scratch across grouped graphs

PR #69 shares the F32 intermediate, Q8_1 packing buffer and route table
across shapes in a single cache. Inputs, ID slots and outputs remain
private to each shape. All launches run in order on the device stream.

On black, the peak live CUDA pool allocation fell **39.41%** with five
shapes. The cache saved 148.94 MiB. The pool reserved less memory too.
The [Nsight Systems counters](history/grouped-pr69/pool.csv) include
initialization and replay. These figures exclude CUDA driver metadata.

| Metric | #68 | #69 |
| --- | ---: | ---: |
| Cache storage, MiB | 343.96 | 195.02 |
| Peak live pool including banks and status, MiB | 377.96 | 229.02 |
| Peak reserved pool, MiB | 384 | 320 |
| Graph instantiations during initial cycles | 15 | 45 |
| Graph instantiations during 75 warm hits | 0 | 0 |

### Alternating cycles

Each depth visits 128, 512, 1024, 2048 and 4096 rows in order.
Numbers run from #68 to #69. Cold is the first cycle including uploads,
setup and first launches. Other columns show median times for the next
five cycles. Resident reuses inputs on the GPU. Refresh uploads input
and IDs every time with capacity five or one. All paths include output
download and the ID check. The #68 results come from saved data.

| Stages | Cold ms | Resident ms | Change | Refresh 5 ms | Change | Refresh 1 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 7.103 → 7.310 | 3.496 → 3.473 | -0.64% | 4.734 → 4.732 | -0.04% | 12.658 → 6.663 |
| 4 | 16.666 → 15.573 | 5.562 → 5.510 | -0.93% | 6.655 → 6.493 | -2.43% | 16.513 → 10.620 |
| 8 | 25.025 → 23.826 | 9.618 → 9.591 | -0.28% | 10.545 → 10.467 | -0.74% | 23.892 → 18.658 |

The five-entry resident cycle changed by less than 1% at each depth.
Individual timings can vary between runs. With capacity one, the cache
retains scratch even when the largest entry is evicted. This saves
repeated allocation work but can retain more bytes for a small shape.

The ascending order grows scratch four times per depth. Rebinding
earlier shapes adds 30 graph instantiations in total. The cache records
these graphs without running the earlier shapes again. Preparing the
largest requirements first avoids this growth. Each cold cycle is a
single observation. The [warm trace](history/grouped-pr69/trace.csv)
shows stable graph nodes per shape, no pool allocations and no input
uploads on all 75 resident hits.

### Per-shape resident replay

| Rows | Stages | #68 ms | #69 ms | Change | Live MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.129 | 0.129 | +0.02% | 377.96 → 229.02 |
| 512 | 2 | 0.329 | 0.322 | -2.09% | 377.96 → 229.02 |
| 1024 | 2 | 0.482 | 0.476 | -1.30% | 377.96 → 229.02 |
| 2048 | 2 | 0.873 | 0.870 | -0.44% | 377.96 → 229.02 |
| 4096 | 2 | 1.683 | 1.670 | -0.77% | 377.96 → 229.02 |
| 128 | 4 | 0.179 | 0.178 | -0.38% | 377.96 → 229.02 |
| 512 | 4 | 0.485 | 0.490 | +1.02% | 377.96 → 229.02 |
| 1024 | 4 | 0.718 | 0.707 | -1.48% | 377.96 → 229.02 |
| 2048 | 4 | 1.384 | 1.373 | -0.78% | 377.96 → 229.02 |
| 4096 | 4 | 2.796 | 2.753 | -1.54% | 377.96 → 229.02 |
| 128 | 8 | 0.291 | 0.290 | -0.40% | 377.96 → 229.02 |
| 512 | 8 | 0.813 | 0.820 | +0.86% | 377.96 → 229.02 |
| 1024 | 8 | 1.186 | 1.191 | +0.47% | 377.96 → 229.02 |
| 2048 | 8 | 2.398 | 2.383 | -0.63% | 377.96 → 229.02 |
| 4096 | 8 | 4.928 | 4.917 | -0.23% | 377.96 → 229.02 |

To compare saved samples, run
`python3 -B benchmarks/performance/grouped_shared.py benchmarks/performance/history/grouped-pr69`.
To reproduce on Linux with CUDA and Nsight Systems, export the saved
#68 report to `cache68.sqlite` and collect the new run.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
d=$(mktemp -d)
"$p" --check-cache > "$d/verify.log"
"$p" --cache > "$d/cache.csv"
"$p" --refresh-one > "$d/one.csv"
"$p" --refresh-five > "$d/five.csv"
nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
  --cpuctxsw=none --trace=cuda --export=sqlite -o "$d/cache" "$p" --cache
python3 -B benchmarks/performance/grouped_shared.py "$d" --traces cache68.sqlite "$d/cache.sqlite"
```

## Preallocated grouped graph scratch

PR #70 reserves the maximum storage needed by each temporary buffer
before recording the first graph. The cache still prepares shapes in
ascending order on black. For each depth, it visits 128, 512, 1024,
2048 and 4096 rows with capacity five. The comparison uses the saved
#69 timings and Nsight Systems trace.

Across the three depths, preparation fell from 27.975 to 18.768 ms
(−32.91%). Nsight Systems recorded exactly one graph per shape and
depth. All 90 launches used the same node IDs as the first launch of
their respective shapes. The 75 warm hits required no device allocations
or input transfers in the resident run.

| Metric | #69 | #70 |
| --- | ---: | ---: |
| Initial graph instantiations | 45 | 15 |
| Extra instantiations during growth | 30 | 0 |
| Warm instantiations | 0 | 0 |
| Cache after five shapes, MiB | 195.02 | 195.02 |
| Peak live pool, MiB | 229.02 | 229.02 |
| Peak reserved pool, MiB | 320 | 256 |

The tradeoff is earlier allocation. At 128 rows the cache already
holds 164.79 MiB, up from 5.67 MiB. The initial reservation alone
is 164.29 MiB. Live pool measurements include the shared banks and
status word. Reserved capacity includes unused CUDA pool space.
Neither metric counts internal graph metadata.

### Initialization and replay

Each arrow compares #69 with #70. Preparation sums input uploads,
workspace setup, direct warmup, ID checks and graph instantiation for
all five shapes. The first preparation includes the reservation call.
First cycle adds the first launch and download for each shape. Resident
and Refresh 5 are median times for the next five cycles, including output
downloads and status checks. Refresh 5 also updates inputs and IDs.

| Stages | Preparation ms | Change | Graphs | First cycle ms | Resident ms | Change | Refresh 5 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3.811 → 3.553 | -6.77% | 15 → 5 | 7.310 → 7.169 | 3.473 → 3.520 | +1.35% | 4.732 → 4.510 |
| 4 | 10.031 → 5.552 | -44.65% | 15 → 5 | 15.573 → 11.192 | 5.510 → 5.515 | +0.08% | 6.493 → 6.600 |
| 8 | 14.133 → 9.663 | -31.63% | 15 → 5 | 23.826 → 19.301 | 9.591 → 9.580 | -0.12% | 10.467 → 10.544 |

Initialization is a single observation per depth. The [trace counters](history/grouped-pr70/init.csv)
show that the first stream synchronization after uploading input at
depths four and eight fell from about 4 ms to under 0.1 ms. The prior
depth releases its buffers just before the next depth begins. The
observed time savings include this synchronization change as well as
fewer graph instantiations. Warm performance varies by shape.

### Resident replay by shape

| Rows | Stages | #69 ms | #70 ms | Change |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.129 | 0.130 | +0.24% |
| 512 | 2 | 0.322 | 0.327 | +1.56% |
| 1024 | 2 | 0.476 | 0.489 | +2.73% |
| 2048 | 2 | 0.870 | 0.888 | +2.18% |
| 4096 | 2 | 1.670 | 1.685 | +0.90% |
| 128 | 4 | 0.178 | 0.178 | +0.02% |
| 512 | 4 | 0.490 | 0.487 | -0.71% |
| 1024 | 4 | 0.707 | 0.708 | +0.02% |
| 2048 | 4 | 1.373 | 1.381 | +0.58% |
| 4096 | 4 | 2.753 | 2.762 | +0.32% |
| 128 | 8 | 0.290 | 0.287 | -1.07% |
| 512 | 8 | 0.820 | 0.817 | -0.33% |
| 1024 | 8 | 1.191 | 1.186 | -0.46% |
| 2048 | 8 | 2.383 | 2.385 | +0.08% |
| 4096 | 8 | 4.917 | 4.909 | -0.15% |

The [preparation samples](history/grouped-pr70/cache.csv) include the
[reservation timings](history/grouped-pr70/reserve.csv) once per depth.
The latter measure host submission. Pending device work completes at
the next synchronization. To inspect saved results, run
`python3 -B benchmarks/performance/grouped_reserve.py benchmarks/performance/history/grouped-pr70`.

To collect a new run on Linux with CUDA, export the archived #69 report
to `cache69.sqlite` and run the following commands.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
d=$(mktemp -d)
"$p" --check-cache > "$d/verify.log"
"$p" --cache > "$d/cache.csv" 2> "$d/reserve.csv"
"$p" --refresh-one > "$d/one.csv"
"$p" --refresh-five > "$d/five.csv"
nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
  --cpuctxsw=none --trace=cuda --export=sqlite -o "$d/cache" "$p" --cache
python3 -B benchmarks/performance/grouped_reserve.py "$d" --traces cache69.sqlite "$d/cache.sqlite"
```

## Grouped graph cache budgets

PR #71 selects reservation when the planned working set fits the cache
byte limit. Otherwise the cache grows on demand and evicts entries when
necessary. On black, all five shapes fit at **204,497,920 bytes**. This
includes 172,266,496 bytes of shared scratch and 32,231,424 bytes of
inputs, ID slots and outputs. At this limit all 75 revisits hit the
cache. One byte below it, the two smallest shapes evict each other.
At 190 MiB the same hit count costs more because the two largest
shapes miss instead. At 181 MiB only the 128-row shape hits every cycle.

### Cycle time and storage

Case labels are saved PRs or #71 cache budgets in bytes. The five
budgets are 181 MiB, 190 MiB, one byte below the threshold, the exact
threshold and 256 MiB. The #69 and #70 data come from their original
measurements. Each depth visits 128, 512, 1024, 2048 and 4096 rows in
order with capacity five.

| Case | Policy | Init ms | Graphs cold / warm | Hits | 2 stages ms | 4 stages ms | 8 stages ms | Cache MiB | Live MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #69 | dynamic | 27.975 | 45 / 0 | 75/75 | 3.473 | 5.510 | 9.591 | 195.02 | 229.02 | 320 |
| #70 | reserve | 18.768 | 15 / 0 | 75/75 | 3.520 | 5.515 | 9.580 | 195.02 | 229.02 | 256 |
| 189792256 | dynamic | 26.714 | 36 / 60 | 15/75 | 6.829 | 10.876 | 18.315 | 180.92 | 214.92 | 320 |
| 199229440 | dynamic | 26.733 | 42 / 30 | 45/75 | 5.974 | 9.693 | 16.884 | 186.96 | 220.96 | 320 |
| 204497919 | dynamic | 30.628 | 42 / 30 | 45/75 | 4.099 | 6.476 | 11.110 | 194.52 | 228.52 | 320 |
| 204497920 | reserve | 19.765 | 15 / 0 | 75/75 | 3.606 | 5.688 | 9.757 | 195.02 | 229.02 | 256 |
| 268435456 | reserve | 19.945 | 15 / 0 | 75/75 | 3.825 | 5.836 | 9.829 | 195.02 | 229.02 | 256 |

Init sums first-visit preparation over all depths, including planning,
reservation, uploads, warmup and capture. It excludes the first graph
launch. Graph counts are instantiations during the initial and subsequent
cycles, including rebinds and misses. The three stage columns report
median time per five-shape cycle over five subsequent cycles. They
include lookup, replay, output download, status checks and any miss
preparation. Host input generation is outside the timer.

At the threshold initialization took 19.765 ms versus 27.975 ms for #69
and 18.768 ms for #70. The warm four-stage cycle took 5.688 ms versus
5.510 and 5.515 ms respectively. Increasing the limit to 256 MiB did
not change hit rate or storage. Timings are single runs per budget and
small differences can include run-to-run variation.

Cache is peak live storage counted against the limit. Live adds 34 MiB
of shared banks and four bytes of status. Reserved is the peak CUDA
pool reservation, including unused space. A cache byte limit does not
bound total process VRAM. Driver metadata is excluded.

### Time per visit

Values are milliseconds, including any re-upload and re-capture. Each
cell is the median of five revisits. Per-budget folders contain
`cache.csv` with per-shape preparation and execution, `budget.csv` with
Nsight counts and memory, `reserve.csv` with the initial scratch size,
and CPU comparison results in `verify.log`.

| Rows | Stages | #69 | #70 | 189792256 | 199229440 | 204497919 | 204497920 | 268435456 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 0.129 | 0.130 | 0.130 | 0.129 | 0.289 | 0.132 | 0.137 |
| 512 | 2 | 0.322 | 0.327 | 0.646 | 0.329 | 0.650 | 0.334 | 0.343 |
| 1024 | 2 | 0.476 | 0.489 | 0.940 | 0.479 | 0.490 | 0.494 | 0.515 |
| 2048 | 2 | 0.870 | 0.888 | 1.745 | 1.727 | 0.929 | 0.905 | 0.972 |
| 4096 | 2 | 1.670 | 1.685 | 3.358 | 3.308 | 1.745 | 1.750 | 1.850 |
| 128 | 4 | 0.178 | 0.178 | 0.180 | 0.178 | 0.424 | 0.184 | 0.187 |
| 512 | 4 | 0.490 | 0.487 | 0.984 | 0.493 | 0.996 | 0.498 | 0.504 |
| 1024 | 4 | 0.707 | 0.708 | 1.436 | 0.713 | 0.741 | 0.731 | 0.755 |
| 2048 | 4 | 1.373 | 1.381 | 2.756 | 2.780 | 1.438 | 1.415 | 1.461 |
| 4096 | 4 | 2.753 | 2.762 | 5.494 | 5.525 | 2.831 | 2.845 | 2.915 |
| 128 | 8 | 0.290 | 0.287 | 0.276 | 0.286 | 0.655 | 0.290 | 0.294 |
| 512 | 8 | 0.820 | 0.817 | 1.546 | 0.820 | 1.683 | 0.812 | 0.832 |
| 1024 | 8 | 1.191 | 1.186 | 2.259 | 1.176 | 1.219 | 1.207 | 1.222 |
| 2048 | 8 | 2.383 | 2.385 | 4.616 | 4.801 | 2.449 | 2.441 | 2.464 |
| 4096 | 8 | 4.917 | 4.909 | 9.623 | 9.813 | 5.082 | 4.975 | 5.050 |

Read the comparison with
`python3 -B benchmarks/performance/grouped_budget.py benchmarks/performance/history/grouped-pr71`.
For a new run, use Linux with CUDA and Nsight Systems. The optional
byte argument enables automatic planning. Omitting it keeps the #70
reservation benchmark.

```sh
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
root=$(mktemp -d)
for n in 189792256 199229440 204497919 204497920 268435456; do
  d="$root/$n"
  mkdir -p "$d"
  "$p" --check-cache "$n" > "$d/verify.log" 2>&1
  "$p" --cache "$n" > "$d/cache.csv" 2> "$d/reserve.csv"
  nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
    --cpuctxsw=none --trace=cuda --export=sqlite -o "$d/cache" "$p" --cache "$n"
done
python3 -B benchmarks/performance/grouped_budget.py "$root" --traces "$root"
```

## Grouped graph eviction

At 190 MiB, #72 cut median cycle time by 13.2%, 16.3% and 16.7%
for 2, 4 and 8 stages despite fewer hits. The [saved #71 run](history/grouped-pr71/metadata.json)
kept 128, 512 and 1024 rows. The [new policy](../../tensor-engine-cuda/README.md#set-a-grouped-cache-byte-budget)
kept 128 and 4096 rows. Every warm 4096-row visit hit, bringing the
eight-stage median for that shape from 9.813 to 4.921 ms. Rebuilding
512 and 1024 rows raised their medians from 0.820 and 1.176 ms to
1.645 and 2.386 ms. Peak live bytes increased by 2.02 MiB.

At 181 MiB both policies hit only at 128 rows. The eight-stage cycle
was 3.6% slower. At the other three budgets uniform hits and graph
counts also matched #71. Each budget has one timing run, so small
changes with identical eviction behavior may reflect run variation.

The [#72 measurements](history/grouped-pr72/metadata.json) use the same black GPU,
timers and memory accounting as [#71](#grouped-graph-cache-budgets).
Uniform visits 128, 512, 1024, 2048 and 4096 rows once per cycle.
Skew uses the same cold cycle, then visits 128, 512, 1024, 512, 2048,
512, 4096 and 512 rows. At one byte below full residency, 512 rows hit
57 of 60 times while 1024 rows hit 3 of 15 times. No saved #71 skew
run exists. Compare cycle times only within the same sequence.

Hits count warm lookups. Graphs count Nsight instantiations across
all depths. Init sums first-cycle preparation. Stage times are median
warm cycles including misses, recorded separately from tracing.
Cache, live allocations and reserved pool capacity are peak values.

| Case | Bytes | Hits | Graphs cold / warm | Init ms | 2 stages ms | 4 stages ms | 8 stages ms | Cache MiB | Live MiB | Reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #71 | 189792256 | 15/75 | 36 / 60 | 26.714 | 6.829 | 10.876 | 18.315 | 180.92 | 214.92 | 320 |
| uniform | 189792256 | 15/75 | 36 / 60 | 27.150 | 6.848 | 10.947 | 18.972 | 180.92 | 214.92 | 320 |
| skew | 189792256 | 57/120 | 36 / 63 | 27.547 | 7.993 | 12.448 | 21.616 | 180.92 | 214.92 | 320 |
| #71 | 199229440 | 45/75 | 42 / 30 | 26.733 | 5.974 | 9.693 | 16.884 | 186.96 | 220.96 | 320 |
| uniform | 199229440 | 30/75 | 39 / 45 | 27.633 | 5.188 | 8.115 | 14.065 | 188.98 | 222.98 | 320 |
| skew | 199229440 | 72/120 | 39 / 48 | 27.721 | 6.138 | 9.560 | 16.003 | 188.98 | 222.98 | 320 |
| #71 | 204497919 | 45/75 | 42 / 30 | 30.628 | 4.099 | 6.476 | 11.110 | 194.52 | 228.52 | 320 |
| uniform | 204497919 | 45/75 | 42 / 30 | 28.306 | 3.904 | 6.177 | 10.710 | 194.52 | 228.52 | 320 |
| skew | 204497919 | 90/120 | 42 / 30 | 30.364 | 5.268 | 7.918 | 13.195 | 194.52 | 228.52 | 320 |
| #71 | 204497920 | 75/75 | 15 / 0 | 19.765 | 3.606 | 5.688 | 9.757 | 195.02 | 229.02 | 256 |
| uniform | 204497920 | 75/75 | 15 / 0 | 19.179 | 3.542 | 5.532 | 9.614 | 195.02 | 229.02 | 256 |
| skew | 204497920 | 120/120 | 15 / 0 | 19.136 | 4.505 | 7.011 | 12.033 | 195.02 | 229.02 | 256 |
| #71 | 268435456 | 75/75 | 15 / 0 | 19.945 | 3.825 | 5.836 | 9.829 | 195.02 | 229.02 | 256 |
| uniform | 268435456 | 75/75 | 15 / 0 | 19.382 | 3.491 | 5.533 | 9.621 | 195.02 | 229.02 | 256 |
| skew | 268435456 | 120/120 | 15 / 0 | 19.004 | 4.511 | 7.000 | 12.014 | 195.02 | 229.02 | 256 |

Run `python3 -B benchmarks/performance/grouped_eviction.py` to compare
saved results. To collect new data, repeat the preceding budget loop
with `d="$root/uniform/$n"`, then with `d="$root/skew/$n"` and
`--skew` after the budget in all three example invocations. Replace
the final reporting command with
`python3 -B benchmarks/performance/grouped_eviction.py "$root" --traces "$root"`.
The report checks the shape sequence, graph node counts, warm misses
and live allocation sizes against the traces.

## Grouped graph warmup reuse

At 181 MiB the uniform eight-stage cycle fell from 18.972 to 10.905 ms
(42.5% less time). At 190 MiB it fell 27.0%. With frequent 512-row
visits the corresponding savings were 38.1% and 20.7%. At full residency
the warm cycles have no misses. The uniform eight-stage cycle at 256 MiB
rose 0.54%. Small differences may reflect variation between single runs.

The [#73 sweep](history/grouped-pr73/metadata.json) uses the same black GPU
and sequences as the [saved #72 sweep](history/grouped-pr72/metadata.json).
Preparation still uploads inputs, computes and checks the warmup and
records the graph on a miss. The first consumer reads the existing output
instead of replaying the chain. Peak storage, hits and graph instantiations
matched #72 in all ten cases. Across 1,125 visits, Nsight Systems confirmed
one direct chain on each of 150 cold and 276 warm misses, and one replay
on each of 699 hits. The trace reader uses output downloads as visit
boundaries and checks kernel counts separately for both paths.

Cold prep sums first-cycle preparation across all three depths. Each
depth shows median preparation and median total time in milliseconds per
warm cycle over five cycles, timed without tracing. Total includes
preparation, lookup, any replay, download and error checks. Input
generation is excluded. Uniform cycles contain five visits and skew
cycles contain eight. Cache measures budgeted storage. Live includes
shared weights and status. Reserved measures CUDA pool capacity.

| Sequence | Bytes | PR | Cold prep | 2 prep | 2 total | 4 prep | 4 total | 8 prep | 8 total | Cache MiB | Live MiB | Reserved MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 189792256 | #72 | 27.150 | 3.272 | 6.848 | 5.345 | 10.947 | 9.334 | 18.972 | 180.92 | 214.92 | 320 |
| uniform | 189792256 | #73 | 26.967 | 3.186 | 4.898 | 5.271 | 6.839 | 9.240 | 10.905 | 180.92 | 214.92 | 320 |
| uniform | 199229440 | #72 | 27.633 | 1.630 | 5.188 | 2.557 | 8.115 | 4.426 | 14.065 | 188.98 | 222.98 | 320 |
| uniform | 199229440 | #73 | 27.106 | 1.567 | 4.080 | 2.499 | 6.157 | 4.352 | 10.273 | 188.98 | 222.98 | 320 |
| uniform | 204497919 | #72 | 28.306 | 0.435 | 3.904 | 0.668 | 6.177 | 1.131 | 10.710 | 194.52 | 228.52 | 320 |
| uniform | 204497919 | #73 | 27.998 | 0.433 | 3.695 | 0.659 | 5.718 | 1.122 | 9.807 | 194.52 | 228.52 | 320 |
| uniform | 204497920 | #72 | 19.179 | 0.000 | 3.542 | 0.000 | 5.532 | 0.000 | 9.614 | 195.02 | 229.02 | 256 |
| uniform | 204497920 | #73 | 18.682 | 0.000 | 3.484 | 0.000 | 5.509 | 0.000 | 9.620 | 195.02 | 229.02 | 256 |
| uniform | 268435456 | #72 | 19.382 | 0.000 | 3.491 | 0.000 | 5.533 | 0.000 | 9.621 | 195.02 | 229.02 | 256 |
| uniform | 268435456 | #73 | 19.299 | 0.000 | 3.498 | 0.000 | 5.551 | 0.000 | 9.673 | 195.02 | 229.02 | 256 |
| skew | 189792256 | #72 | 27.547 | 3.337 | 7.993 | 5.341 | 12.448 | 9.453 | 21.616 | 180.92 | 214.92 | 320 |
| skew | 189792256 | #73 | 26.512 | 3.181 | 5.717 | 5.197 | 8.255 | 9.222 | 13.387 | 180.92 | 214.92 | 320 |
| skew | 199229440 | #72 | 27.721 | 1.638 | 6.138 | 2.563 | 9.560 | 4.293 | 16.003 | 188.98 | 222.98 | 320 |
| skew | 199229440 | #73 | 27.072 | 1.587 | 5.241 | 2.536 | 7.731 | 4.376 | 12.683 | 188.98 | 222.98 | 320 |
| skew | 204497919 | #72 | 30.364 | 0.633 | 5.268 | 0.915 | 7.918 | 1.496 | 13.195 | 194.52 | 228.52 | 320 |
| skew | 204497919 | #73 | 28.903 | 0.578 | 4.684 | 0.884 | 7.236 | 1.439 | 11.970 | 194.52 | 228.52 | 320 |
| skew | 204497920 | #72 | 19.136 | 0.000 | 4.505 | 0.000 | 7.011 | 0.000 | 12.033 | 195.02 | 229.02 | 256 |
| skew | 204497920 | #73 | 18.840 | 0.000 | 4.453 | 0.000 | 7.002 | 0.000 | 12.031 | 195.02 | 229.02 | 256 |
| skew | 268435456 | #72 | 19.004 | 0.000 | 4.511 | 0.000 | 7.000 | 0.000 | 12.014 | 195.02 | 229.02 | 256 |
| skew | 268435456 | #73 | 18.614 | 0.000 | 4.466 | 0.000 | 7.018 | 0.000 | 12.055 | 195.02 | 229.02 | 256 |

At 181 MiB, median uniform eight-stage visit times including preparation
show where the savings came from.

| Rows | #72 ms | #73 ms |
| ---: | ---: | ---: |
| 128 | 0.293 | 0.289 |
| 512 | 1.636 | 0.942 |
| 1024 | 2.387 | 1.390 |
| 2048 | 4.800 | 2.741 |
| 4096 | 9.857 | 5.551 |

Run `python3 -B benchmarks/performance/grouped_warmup.py` for the saved
comparison. For fresh samples follow the [eviction sweep](#grouped-graph-eviction),
using `--reuse-cache` in place of `--cache` in both timing and profiling
commands. Keep `--check-cache` for validation against the host sum of
individual GPU outputs. Finish with
`python3 -B benchmarks/performance/grouped_warmup.py "$root" --traces "$root"`.

## Shared grouped graph I/O

The [#74 sweep](history/grouped-pr74/metadata.json) on black reduced
the five-shape residency threshold from 204,497,920 to 189,174,784
bytes (14.61 MiB or 7.49%). Shared scratch still costs 164.29 MiB.
One 8 MiB input, 128 KiB of IDs and one 8 MiB sum replace 30.74 MiB
of private I/O. A [one-byte shortfall](history/grouped-pr74/below.log)
rejects this fixed plan before allocation. The [#73 baseline](history/grouped-pr73/metadata.json)
has no sample at the new minimum.

At 181 MiB the uniform two-, four- and eight-stage cycles fell by
28.1%, 18.4% and 11.6%. At 190 MiB the savings were 13.2%, 10.3%
and 6.5%. At the old threshold all graphs already fit and those
cycles increased by 1.2%, 1.2% and 0.5%. Each configuration has one
timing run. Small differences can include run variation.

The [shared cache](../../tensor-engine-cuda/README.md#share-grouped-graph-input-and-output-buffers)
reads prefixes of a single upload. This works here because the generator
starts with the same values and IDs at every size. For independent data,
the refresh control uploads the active input and IDs on every visit
using the same fixture values. At 190 MiB the uniform eight-stage time
increased from 9.603 to 10.602 ms with uploads, above #73's 10.273 ms.
Use the private cache when independent inputs must stay on the GPU.

Hits count warm graph lookups across all depths. Graph counts include
cold and warm instantiations in separate Nsight runs. Times are median
milliseconds per warm cycle over five cycles, including final download
and synchronization. Uniform visits 128, 512, 1024, 2048 and 4096 rows
once. Skew visits 512 rows four times per cycle as in #73. The refresh
column includes transfers. Other #74 timings reuse resident prefixes.
Cache, live allocations including weights and status, and CUDA pool
reservation are peak values for resident runs. Driver metadata is excluded.

| Sequence | Budget B | PR | Hits | Graphs cold / warm | 2 ms | 4 ms | 8 ms | 8 refresh ms | Cache MiB | Live MiB | Pool MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 189174784 | #74 | 75/75 | 15 / 0 | 3.523 | 5.600 | 9.661 | 10.700 | 180.41 | 214.41 | 224 |
| uniform | 189792256 | #73 | 15/75 | 36 / 60 | 4.898 | 6.839 | 10.905 | — | 180.92 | 214.92 | 320 |
| uniform | 189792256 | #74 | 75/75 | 15 / 0 | 3.523 | 5.581 | 9.640 | 10.659 | 180.41 | 214.41 | 224 |
| uniform | 199229440 | #73 | 30/75 | 39 / 45 | 4.080 | 6.157 | 10.273 | — | 188.98 | 222.98 | 320 |
| uniform | 199229440 | #74 | 75/75 | 15 / 0 | 3.542 | 5.526 | 9.603 | 10.602 | 180.41 | 214.41 | 224 |
| uniform | 204497919 | #73 | 45/75 | 42 / 30 | 3.695 | 5.718 | 9.807 | — | 194.52 | 228.52 | 320 |
| uniform | 204497919 | #74 | 75/75 | 15 / 0 | 3.491 | 5.535 | 9.611 | 10.783 | 180.41 | 214.41 | 224 |
| uniform | 204497920 | #73 | 75/75 | 15 / 0 | 3.484 | 5.509 | 9.620 | — | 195.02 | 229.02 | 256 |
| uniform | 204497920 | #74 | 75/75 | 15 / 0 | 3.524 | 5.577 | 9.673 | 10.420 | 180.41 | 214.41 | 224 |
| uniform | 268435456 | #73 | 75/75 | 15 / 0 | 3.498 | 5.551 | 9.673 | — | 195.02 | 229.02 | 256 |
| uniform | 268435456 | #74 | 75/75 | 15 / 0 | 3.513 | 5.520 | 9.650 | 10.345 | 180.41 | 214.41 | 224 |
| skew | 189174784 | #74 | 120/120 | 15 / 0 | 4.472 | 7.001 | 12.045 | 12.941 | 180.41 | 214.41 | 224 |
| skew | 189792256 | #73 | 57/120 | 36 / 63 | 5.717 | 8.255 | 13.387 | — | 180.92 | 214.92 | 320 |
| skew | 189792256 | #74 | 120/120 | 15 / 0 | 4.476 | 6.991 | 12.035 | 13.395 | 180.41 | 214.41 | 224 |
| skew | 199229440 | #73 | 72/120 | 39 / 48 | 5.241 | 7.731 | 12.683 | — | 188.98 | 222.98 | 320 |
| skew | 199229440 | #74 | 120/120 | 15 / 0 | 4.557 | 7.048 | 12.140 | 12.981 | 180.41 | 214.41 | 224 |
| skew | 204497919 | #73 | 90/120 | 42 / 30 | 4.684 | 7.236 | 11.970 | — | 194.52 | 228.52 | 320 |
| skew | 204497919 | #74 | 120/120 | 15 / 0 | 4.461 | 7.039 | 11.997 | 13.351 | 180.41 | 214.41 | 224 |
| skew | 204497920 | #73 | 120/120 | 15 / 0 | 4.453 | 7.002 | 12.031 | — | 195.02 | 229.02 | 256 |
| skew | 204497920 | #74 | 120/120 | 15 / 0 | 4.443 | 7.054 | 12.055 | 12.963 | 180.41 | 214.41 | 224 |
| skew | 268435456 | #73 | 120/120 | 15 / 0 | 4.466 | 7.018 | 12.055 | — | 195.02 | 229.02 | 256 |
| skew | 268435456 | #74 | 120/120 | 15 / 0 | 4.443 | 6.964 | 11.976 | 13.008 | 180.41 | 214.41 | 224 |

Median uniform eight-stage visit time at 181 MiB, including any misses,
was as follows.

| Rows | #73 ms | #74 ms |
| ---: | ---: | ---: |
| 128 | 0.289 | 0.295 |
| 512 | 0.942 | 0.819 |
| 1024 | 1.390 | 1.202 |
| 2048 | 2.741 | 2.403 |
| 4096 | 5.551 | 4.923 |

Run `python3 -B benchmarks/performance/grouped_shared_io.py` to read the
saved comparison. Each directory also includes per-visit refresh times
for all depths. For fresh samples use Bash on Linux with CUDA and Nsight
Systems.

```bash
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
root=$(mktemp -d)
for mode in uniform skew; do
  args=()
  if [ "$mode" = skew ]; then args=(--skew); fi
  for n in 189174784 189792256 199229440 204497919 204497920 268435456; do
    d="$root/$mode/$n"
    mkdir -p "$d"
    "$p" --check-shared "$n" "${args[@]}" > "$d/verify.log" 2>&1
    "$p" --shared-cache "$n" "${args[@]}" > "$d/cache.csv" 2> "$d/reserve.csv"
    "$p" --shared-refresh "$n" "${args[@]}" > "$d/refresh.csv" 2> "$d/refresh-reserve.csv"
    nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
      --cpuctxsw=none --trace=cuda --export=sqlite -o "$d/cache" "$p" --shared-cache "$n" "${args[@]}"
  done
done
python3 -B benchmarks/performance/grouped_shared_io.py "$root" --traces "$root"
```

## Grouped transfer overlap

At 256 MiB the [#75 pipeline](../../tensor-engine-cuda/README.md#overlap-grouped-uploads-and-computation)
cut uniform 2/4/8-stage cycle times by 12.9%, 15.5% and 9.5% against
[saved #74 refresh timings](history/grouped-pr74/metadata.json).
The eight-stage cycle fell from 10.345 to 9.358 ms. Against the #75
serial control with identical changing data it fell 14.2%. Peak live
GPU allocations increased by 8.125 MiB to 222.54 MiB. The CUDA pool
still reserved 224 MiB. Staging also pins 8.125 MiB of host memory.

The [#75 sweep](history/grouped-pr75/metadata.json) used black and the
same five shape sizes. Every visit rotates the activation values, sets
the first element from the visit number and offsets the IDs modulo 32.
The #74 refresh run transferred the same values for each shape. The
minimum-budget #75 control isolates the effect of enabling prefetch
with the new workload. The second slot fits 128 rows at 181 MiB,
1024 at 184 MiB and 4096 at 197,694,464 bytes (188.54 MiB).
At 181 MiB most transfers still run serially.

Stage columns give **#74 / #75** median wall milliseconds per warm
cycle. Uniform visits 128, 512, 1024, 2048 and 4096 rows. Skew inserts
512 rows between every pair of larger visits and after 4096. #75 uses
one cold cycle in the same order and five timed cycles. The timer
includes host staging, uploads, computation, all output downloads and
error checks. It excludes input generation and pipeline construction.
#75 keeps the complete cycle of host results until return. The pinned
column excludes ordinary host vectors. Cache, live and pool peaks refer
to #75. #74 used 180.41, 214.41 and 224 MiB respectively at every
matching budget. No #74 sample exists for the two added budgets.

| Order | Budget B | 2 ms | 4 ms | 8 ms | H2D overlap | Cache MiB | Live MiB | Pool MiB | Pinned MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 189174784 | 4.579 / 4.780 | 6.659 / 6.817 | 10.700 / 10.902 | 0.0% | 180.41 | 214.41 | 224 | 0.000 |
| uniform | 189792256 | 4.553 / 4.633 | 6.575 / 6.571 | 10.659 / 10.645 | 4.0% | 180.67 | 214.67 | 224 | 8.125 |
| uniform | 192937984 | — / 4.555 | — / 6.608 | — / 10.607 | 12.6% | 182.44 | 216.44 | 224 | 8.125 |
| uniform | 197694464 | — / 3.885 | — / 5.400 | — / 9.341 | 51.2% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 199229440 | 4.597 / 4.535 | 6.575 / 7.643 | 10.602 / 10.894 | 33.3% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 204497919 | 4.534 / 4.076 | 6.646 / 5.494 | 10.783 / 9.403 | 37.9% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 204497920 | 4.504 / 3.960 | 6.429 / 5.573 | 10.420 / 9.624 | 59.8% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 268435456 | 4.517 / 3.936 | 6.437 / 5.441 | 10.345 / 9.358 | 60.0% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 189174784 | 5.606 / 6.139 | 8.034 / 8.535 | 12.941 / 13.461 | 0.0% | 180.41 | 214.41 | 224 | 0.000 |
| skew | 189792256 | 5.852 / 5.968 | 8.344 / 8.402 | 13.395 / 13.270 | 3.5% | 180.67 | 214.67 | 224 | 8.125 |
| skew | 192937984 | — / 5.763 | — / 7.856 | — / 12.424 | 36.4% | 182.44 | 216.44 | 224 | 8.125 |
| skew | 197694464 | — / 5.396 | — / 7.505 | — / 12.011 | 40.7% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 199229440 | 5.642 / 5.444 | 8.081 / 7.779 | 12.981 / 12.138 | 37.1% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 204497919 | 5.749 / 5.492 | 8.278 / 7.655 | 13.351 / 12.295 | 35.9% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 204497920 | 5.642 / 5.414 | 8.115 / 7.603 | 12.963 / 11.943 | 35.4% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 268435456 | 5.652 / 5.386 | 8.066 / 7.569 | 13.008 / 12.276 | 39.2% | 188.54 | 222.54 | 224 | 8.125 |

The first 190 MiB uniform run regressed at four and eight stages. It
is retained above. Three additional #75 runs at that budget produced
eight-stage medians of 9.624, 9.340 and 9.333 ms, and four-stage medians
of 5.559, 5.414 and 5.408 ms. The cause of the variation remains
unconfirmed. Files `repeat1.csv` through `repeat3.csv` retain the samples.

### Check the overlap

Nsight Systems ran separately from wall timing. The overlap column is
the fraction of warm input and ID copy time intersecting the union of
GPU kernel intervals across all depths. It excludes bank setup, CPU
staging and downloads. No warm visit instantiated a graph. At 256 MiB
the average copy and overlapping kernel times per visit were as follows.

| Rows | Uniform copy µs | Overlap µs | Skew copy µs | Overlap µs |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 16.31 | 0.00 | 16.19 | 0.00 |
| 512 | 64.88 | 46.63 | 60.17 | 55.59 |
| 1024 | 130.71 | 94.10 | 129.70 | 89.88 |
| 2048 | 266.90 | 156.34 | 263.16 | 98.44 |
| 4096 | 529.12 | 307.33 | 506.98 | 42.55 |

The first upload has no preceding computation. In the skew sequence a
512-row computation leaves less time to hide the 4096-row upload.
`copies.csv` stores both intervals as durations per visit. `budget.csv`
records graph instantiations and device memory from the same trace.

Run `python3 -B benchmarks/performance/grouped_overlap.py` for the
saved comparison. For a new sweep use Bash on Linux with CUDA and
Nsight Systems. Check the serial, partial and full allocations against
host reductions of separate GPU products.

```bash
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
root=$(mktemp -d)
for mode in uniform skew; do
  args=()
  if [ "$mode" = skew ]; then args=(--skew); fi
  for n in 189174784 189792256 192937984 197694464 199229440 204497919 204497920 268435456; do
    d="$root/$mode/$n"
    mkdir -p "$d"
    "$p" --pipeline "$n" "${args[@]}" > "$d/times.csv"
    nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
      --cpuctxsw=none --trace=cuda --export=sqlite -o "$d/cache" "$p" --pipeline "$n" "${args[@]}"
    if [ "$n" -le 197694464 ]; then
      "$p" --check-pipeline "$n" "${args[@]}" > "$d/check.csv" 2> "$d/verify.log"
    fi
  done
done
python3 -B benchmarks/performance/grouped_overlap.py "$root" --traces "$root"
```

## Grouped download overlap

At 256 MiB, [#76](history/grouped-pr76/metadata.json) reduced the
uniform eight-stage cycle from 9.358 to 8.553 ms (8.6%) and the skew
cycle from 12.276 to 10.435 ms (15.0%) against
[saved #75](history/grouped-pr75/metadata.json). Both use fresh values
and IDs on every visit. The [pipeline](../../tensor-engine-cuda/README.md#overlap-grouped-uploads-and-computation)
alternates input and sum allocations. While a graph computes, separate
streams can upload the next batch and download the preceding result.

For these two orders, 190 MiB already fits a second pair for 2048
rows. The primary slot handles 4096. At that budget the uniform
eight-stage cycle was 8.578 ms. The original #75 timing of 10.894 ms
was unusually slow. Its three saved repeats ranged from 9.333 to
9.624 ms, giving a more conservative reduction of 8.1–10.9%.
At 206,083,072 bytes both slots fit 4096 rows. This costs another
8 MiB of GPU storage and another 8 MiB of pinned host storage relative
to #75 at 256 MiB. The larger slot did little for these input orders.
Small timing differences can reflect variation between single runs.

### Timings and memory on black

Uniform visits 128, 512, 1024, 2048 and 4096 rows. Skew visits 128,
512, 1024, 512, 2048, 512, 4096 and 512. Each stage column gives
median wall milliseconds per cycle over five warm cycles. Timing
includes staging, transfers, computation, copying sums into host vectors
and status checks. It excludes generation and construction. All plans
had zero warm graph instantiations. The two added limits have no #75
measurements.

Nsight Systems ran separately. H2D and D2H give the fraction of their
respective warm transfer durations overlapping GPU kernels, pooled
across depths. All three gives the fraction of **output copy time**
overlapping both kernels and uploads. The calculation merges kernel
intervals first and excludes weight uploads and status reads. Cache
counts planned device arrays. Live adds weights and status. Pool is
peak CUDA pool capacity. Pinned counts host staging only.

| Order | Budget B | PR | 2 ms | 4 ms | 8 ms | H2D | D2H | All three | Cache MiB | Live MiB | Pool MiB | Pinned MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 189174784 | #75 | 4.780 | 6.817 | 10.902 | 0.0% | 0.0% | 0.0% | 180.41 | 214.41 | 224 | 0.000 |
| uniform | 189174784 | #76 | 4.709 | 6.714 | 10.723 | 0.0% | 0.0% | 0.0% | 180.41 | 214.41 | 224 | 0.000 |
| uniform | 189441024 | #76 | 4.554 | 6.529 | 10.493 | 4.4% | 0.0% | 0.0% | 180.67 | 214.67 | 224 | 8.125 |
| uniform | 189792256 | #75 | 4.633 | 6.571 | 10.645 | 4.0% | 0.0% | 0.0% | 180.67 | 214.67 | 224 | 8.125 |
| uniform | 189792256 | #76 | 4.548 | 6.471 | 10.402 | 4.5% | 0.5% | 0.0% | 180.92 | 214.92 | 224 | 16.125 |
| uniform | 192937984 | #75 | 4.555 | 6.608 | 10.607 | 12.6% | 0.0% | 0.0% | 182.44 | 216.44 | 224 | 8.125 |
| uniform | 192937984 | #76 | 4.364 | 6.133 | 10.087 | 13.2% | 4.4% | 0.0% | 182.43 | 216.43 | 224 | 16.125 |
| uniform | 197694464 | #75 | 3.885 | 5.400 | 9.341 | 51.2% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 197694464 | #76 | 3.839 | 4.726 | 8.748 | 61.7% | 29.0% | 7.2% | 188.47 | 222.47 | 224 | 16.125 |
| uniform | 199229440 | #75 | 4.535 | 7.643 | 10.894 | 33.3% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 199229440 | #76 | 3.834 | 4.637 | 8.578 | 63.0% | 28.8% | 7.3% | 188.47 | 222.47 | 224 | 16.125 |
| uniform | 204497919 | #75 | 4.076 | 5.494 | 9.403 | 37.9% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 204497919 | #76 | 3.789 | 4.640 | 8.564 | 62.7% | 28.6% | 7.2% | 188.47 | 222.47 | 224 | 16.125 |
| uniform | 204497920 | #75 | 3.960 | 5.573 | 9.624 | 59.8% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 204497920 | #76 | 3.792 | 4.628 | 8.553 | 63.1% | 29.0% | 7.3% | 188.47 | 222.47 | 224 | 16.125 |
| uniform | 206083072 | #76 | 3.806 | 4.622 | 8.571 | 62.8% | 29.0% | 7.3% | 196.54 | 230.54 | 256 | 16.125 |
| uniform | 268435456 | #75 | 3.936 | 5.441 | 9.358 | 60.0% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| uniform | 268435456 | #76 | 3.794 | 4.631 | 8.553 | 61.5% | 29.5% | 7.4% | 196.54 | 230.54 | 256 | 16.125 |
| skew | 189174784 | #75 | 6.139 | 8.535 | 13.461 | 0.0% | 0.0% | 0.0% | 180.41 | 214.41 | 224 | 0.000 |
| skew | 189174784 | #76 | 6.029 | 8.503 | 13.379 | 0.0% | 0.0% | 0.0% | 180.41 | 214.41 | 224 | 0.000 |
| skew | 189441024 | #76 | 5.840 | 8.347 | 13.119 | 3.7% | 0.0% | 0.0% | 180.67 | 214.67 | 224 | 8.125 |
| skew | 189792256 | #75 | 5.968 | 8.402 | 13.270 | 3.5% | 0.0% | 0.0% | 180.67 | 214.67 | 224 | 8.125 |
| skew | 189792256 | #76 | 5.896 | 8.212 | 13.072 | 3.9% | 0.6% | 0.0% | 180.92 | 214.92 | 224 | 16.125 |
| skew | 192937984 | #75 | 5.763 | 7.856 | 12.424 | 36.4% | 0.0% | 0.0% | 182.44 | 216.44 | 224 | 8.125 |
| skew | 192937984 | #76 | 4.616 | 6.215 | 10.457 | 64.7% | 66.3% | 30.7% | 182.43 | 216.43 | 224 | 16.125 |
| skew | 197694464 | #75 | 5.396 | 7.505 | 12.011 | 40.7% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 197694464 | #76 | 4.567 | 6.137 | 10.424 | 64.9% | 66.5% | 30.9% | 188.47 | 222.47 | 224 | 16.125 |
| skew | 199229440 | #75 | 5.444 | 7.779 | 12.138 | 37.1% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 199229440 | #76 | 4.626 | 6.217 | 10.420 | 64.8% | 67.2% | 31.1% | 188.47 | 222.47 | 224 | 16.125 |
| skew | 204497919 | #75 | 5.492 | 7.655 | 12.295 | 35.9% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 204497919 | #76 | 4.571 | 6.179 | 10.477 | 66.9% | 68.8% | 31.3% | 188.47 | 222.47 | 224 | 16.125 |
| skew | 204497920 | #75 | 5.414 | 7.603 | 11.943 | 35.4% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 204497920 | #76 | 4.604 | 6.195 | 10.436 | 66.0% | 68.4% | 31.3% | 188.47 | 222.47 | 224 | 16.125 |
| skew | 206083072 | #76 | 4.593 | 6.188 | 10.403 | 64.6% | 66.9% | 30.5% | 196.54 | 230.54 | 256 | 16.125 |
| skew | 268435456 | #75 | 5.386 | 7.569 | 12.276 | 39.2% | 0.0% | 0.0% | 188.54 | 222.54 | 224 | 8.125 |
| skew | 268435456 | #76 | 4.633 | 6.192 | 10.435 | 64.9% | 66.4% | 31.0% | 196.54 | 230.54 | 256 | 16.125 |

### Why the input order matters

At 256 MiB the final 4096-row uniform result has no following graph
to hide its download. In the skew cycle a 512-row graph follows it.
The last two batches have no further upload to overlap with the
penultimate download. Values below are mean microseconds per warm
output copy across all depths. The final column in each group counts
the time when upload, compute and download were simultaneous.

| Rows | Uniform D2H | With kernels | All three | Skew D2H | With kernels | All three |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 16.99 | 8.84 | 0.00 | 16.93 | 8.19 | 0.00 |
| 512 | 77.05 | 48.51 | 26.52 | 74.99 | 26.38 | 20.09 |
| 1024 | 157.20 | 99.65 | 54.91 | 156.82 | 155.93 | 108.53 |
| 2048 | 281.55 | 167.66 | 0.00 | 319.33 | 270.58 | 216.46 |
| 4096 | 567.78 | 0.00 | 0.00 | 516.19 | 328.73 | 0.00 |

Run `python3 -B benchmarks/performance/grouped_download.py` for the
saved comparison. Each folder contains timings, input and output
interval summaries and graph and pool counts. The `downloads75.csv`
files use the original #75 traces. To regenerate them from SQLite
exports, pass `--baseline-traces` with the #75 export root. For fresh
#76 samples use Bash on Linux with CUDA and Nsight Systems.

```bash
cargo build --locked --release -p tensor-engine-cuda --example grouped_chain
p=target/release/examples/grouped_chain
root=$(mktemp -d)
for mode in uniform skew; do
  args=()
  if [ "$mode" = skew ]; then args=(--skew); fi
  for n in 189174784 189441024 189792256 192937984 197694464 199229440 204497919 204497920 206083072 268435456; do
    d="$root/$mode/$n"
    mkdir -p "$d"
    "$p" --pipeline "$n" "${args[@]}" > "$d/times.csv"
    nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none \
      --cpuctxsw=none --trace=cuda --export=sqlite -o "$d/cache" "$p" --pipeline "$n" "${args[@]}"
    if [ "$n" -le 197694464 ] || [ "$n" -eq 206083072 ]; then
      "$p" --check-pipeline "$n" "${args[@]}" > "$d/check.csv" 2> "$d/verify.log"
    fi
  done
done
python3 -B benchmarks/performance/grouped_download.py "$root" --traces "$root"
```

## Replaying a general CUDA tensor graph

[PR #77](https://github.com/knoguchi/tensor-engine/pull/77) compares
`DeviceSession` with `GraphPipeline` on black. Both execute the same
Float32 graph `sqrt((XW + b)² + 1)` with 512 features and cached weights
and bias. Each visit uploads fresh inputs and returns all outputs. Uniform
order visits 128, 512, 1024, 2048 and 4096 rows. Skew order visits 128, 512,
1024, 512, 2048, 512, 4096 and 512 rows. Times cover a full sequence,
including host staging, transfers and the final drain. First use includes
construction and one sequence, excluding input generation and device creation.
Warm times are medians of five more sequences in separate unprofiled processes
for each path. The primary comparison reuses host output vectors on both paths.

| Order | Live MiB (replay) | Session ms | Replay ms | Time change | Upload | Download | Three-way |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 33.00 | 3.876 | 4.561 | +17.7% | 0.0% | 0.0% | 0.0% |
| uniform | 33.50 | 3.804 | 4.547 | +19.5% | 0.0% | 0.0% | 0.0% |
| uniform | 35.00 | 3.813 | 4.338 | +13.8% | 3.6% | 6.4% | 1.9% |
| uniform | 37.00 | 3.817 | 4.351 | +14.0% | 3.6% | 6.5% | 1.9% |
| uniform | 41.00 | 3.862 | 3.658 | -5.3% | 13.7% | 26.4% | 12.3% |
| uniform | 49.00 | 3.837 | 3.661 | -4.6% | 13.7% | 26.2% | 12.2% |
| skew | 33.00 | 4.903 | 5.555 | +13.3% | 0.0% | 0.0% | 0.0% |
| skew | 33.50 | 4.976 | 5.558 | +11.7% | 0.0% | 0.0% | 0.0% |
| skew | 35.00 | 4.866 | 4.283 | -12.0% | 19.5% | 20.3% | 18.5% |
| skew | 37.00 | 4.858 | 4.271 | -12.1% | 19.3% | 20.3% | 18.5% |
| skew | 41.00 | 4.903 | 4.269 | -12.9% | 19.3% | 20.1% | 18.4% |
| skew | 49.00 | 5.008 | 4.311 | -13.9% | 19.6% | 20.1% | 18.4% |

Session live memory stayed at 17 MiB. The smallest winning secondary slot
held 2048 rows for uniform order and only 512 for skew order. In the latter
case every other input fits that slot. Increasing capacity beyond these
points bought little. A 128-row slot went unused because the first batch
always uses the main slot. First use took 39.7–43.5 ms for replay and
32.0–35.4 ms for the session.

Host allocation matters. In the original run with fresh output vectors at
49 MiB, uniform order took 3.640 vs 4.357 ms, but skew order took 7.647 vs
5.401 ms despite 18.8% three-way overlap. Prefer `run_into` for repeated
sequences. Across both experiments all 936 batch comparisons had zero
maximum absolute difference.

The budget covers tensor storage. One slot needs 33 MiB plus 2052 bytes for
this graph, including weights, bias, scalar, two live temporary buffers and
one input/output pair. Each additional slot row costs 4096 bytes. Nsight
reports four more live bytes for the device status word. The CUDA pool
reserves 32 MiB for the session and 64 MiB for replay. These figures exclude
other driver allocations. Replay also pins 16–24 MiB of host staging memory.

In separate Nsight Systems runs, each transfer percentage is the fraction of
warm DMA time in that direction overlapping any GPU kernel. Three-way overlap
uses download time as its denominator and requires simultaneous upload,
compute and download. The session recorded zero overlap. The report excludes
weight upload and checks kernel counts, graph launches, sizes and visit order.

Reproduce the [saved measurements](history/graph-pr77/metadata.json) with
the following commands. Omit `--skew` for uniform order. Use the revisions in
the metadata for the original allocation and reuse experiments.

```sh
cargo build --release --locked -p tensor-engine-cuda --example graph_pipeline
p=target/release/examples/graph_pipeline
for n in 34605060 35129348 36702212 38799364 42993668 51382276; do
  for mode in check session pipeline; do
    "$p" "$mode" "$n" --skew --reuse
  done
done
python3 benchmarks/performance/graph_pipeline.py
python3 benchmarks/performance/graph_pipeline.py benchmarks/performance/history/graph-pr77/reuse
```

For a new report, save unprofiled session and pipeline stdout under
`ORDER/BUDGET/MODE.csv`. Repeat each command under
`nsys profile --cuda-graph-trace=node --cuda-memory-usage=true --sample=none --cpuctxsw=none --trace=cuda --export=sqlite -o ORDER/BUDGET/MODE`.
Pass the new timing directory and `--traces DIRECTORY` containing the matching
SQLite tree to the report script. It creates per-visit trace CSVs once.

## Shared storage planning for CUDA replay

[PR #78](https://github.com/knoguchi/tensor-engine/pull/78) moves ownership,
size and last-reader analysis into the runtime planner. The CUDA pipeline
still assigns physical buffers at construction. This comparison uses the
same graph, visit orders, timing protocol and reusable host output storage
as the preceding experiment. Only the new pipeline was timed on black.
Positive changes indicate longer warm execution times. First use includes
construction and the cold sequence for #78.

| Order | Budget B | #77 ms | #78 ms | Change | First ms | Graphs | Live MiB | Pool MiB | Pinned MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 34605060 | 4.561 | 4.653 | +2.0% | 39.860 | 5 | 33.00 | 64 | 16 |
| uniform | 35129348 | 4.547 | 4.572 | +0.6% | 41.201 | 6 | 33.50 | 64 | 16.25 |
| uniform | 36702212 | 4.338 | 4.327 | -0.3% | 40.138 | 7 | 35.00 | 64 | 17 |
| uniform | 38799364 | 4.351 | 4.354 | +0.1% | 40.291 | 8 | 37.00 | 64 | 18 |
| uniform | 42993668 | 3.658 | 3.648 | -0.3% | 41.338 | 9 | 41.00 | 64 | 20 |
| uniform | 51382276 | 3.661 | 3.632 | -0.8% | 41.582 | 10 | 49.00 | 64 | 24 |
| skew | 34605060 | 5.555 | 5.714 | +2.9% | 41.471 | 5 | 33.00 | 64 | 16 |
| skew | 35129348 | 5.558 | 5.548 | -0.2% | 45.321 | 6 | 33.50 | 64 | 16.25 |
| skew | 36702212 | 4.283 | 4.265 | -0.4% | 40.718 | 7 | 35.00 | 64 | 17 |
| skew | 38799364 | 4.271 | 4.261 | -0.2% | 41.118 | 8 | 37.00 | 64 | 18 |
| skew | 42993668 | 4.269 | 4.296 | +0.6% | 43.674 | 9 | 41.00 | 64 | 20 |
| skew | 51382276 | 4.311 | 4.278 | -0.8% | 43.636 | 10 | 49.00 | 64 | 24 |

All 468 batch outputs matched DeviceSession exactly. Peak live bytes, pool
reservation, pinned memory and graph instantiations matched the saved #77
results in every cell. Nsight Systems counted 30 launches per uniform run
and 48 per skew run including the cold sequence.

The smallest budget showed the largest slowdowns. Five additional #78
processes per order at that budget gave medians of warm medians of 4.568 ms
(uniform, +0.2%) and 5.593 ms (skew, +0.7%). The original measurements
remain in the table. The follow-up does not establish a consistent 2–3%
regression or a speedup.

Run `python3 benchmarks/performance/graph_storage.py` to compare the
[saved results](history/graph-pr78/metadata.json). For a new run, use
the preceding replay procedure with `--reuse`, saving `check` stderr as
`verify.log` alongside each `pipeline.csv`. Pass the new root and
`--traces DIRECTORY` with the pipeline SQLite files to the script.

## Persistent buffer bindings for CUDA Graphs

[PR #79](https://github.com/knoguchi/tensor-engine/pull/79) uses a runtime
buffer plan for all recorded sizes and allocates both I/O lanes before
capture. A recorder shares a stream and cuBLAS handle across the captures.
The baseline is the saved primary #78 pipeline run with host output reuse.
The graph, orders, GPU and budgets match the preceding experiment. Init is
the constructor alone, measured once per process. Warm is the median of
five sequences after one cold sequence. Positive changes mean longer warm
execution times.

| Order | Budget B | Init #78 ms | Init #79 ms | Warm #78 ms | Warm #79 ms | Change | Live MiB | Graphs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 34605060 | 31.856 | 32.954 | 4.653 | 4.561 | -2.0% | 33.00 | 5 |
| uniform | 35129348 | 33.076 | 33.143 | 4.572 | 4.542 | -0.7% | 33.50 | 6 |
| uniform | 36702212 | 32.419 | 34.061 | 4.327 | 4.395 | +1.6% | 35.00 | 7 |
| uniform | 38799364 | 32.559 | 34.012 | 4.354 | 4.344 | -0.2% | 37.00 | 8 |
| uniform | 42993668 | 34.420 | 34.520 | 3.648 | 3.681 | +0.9% | 41.00 | 9 |
| uniform | 51382276 | 34.808 | 35.703 | 3.632 | 3.752 | +3.3% | 49.00 | 10 |
| skew | 34605060 | 31.882 | 33.193 | 5.714 | 5.571 | -2.5% | 33.00 | 5 |
| skew | 35129348 | 35.380 | 33.523 | 5.548 | 5.572 | +0.4% | 33.50 | 6 |
| skew | 36702212 | 32.419 | 33.668 | 4.265 | 4.312 | +1.1% | 35.00 | 7 |
| skew | 38799364 | 32.883 | 33.891 | 4.261 | 4.305 | +1.0% | 37.00 | 8 |
| skew | 42993668 | 35.097 | 34.762 | 4.296 | 4.386 | +2.1% | 41.00 | 9 |
| skew | 51382276 | 35.311 | 36.479 | 4.278 | 4.328 | +1.2% | 49.00 | 10 |

The fixed-width benchmark already reused equal-sized temporaries in #78.
Both versions used the same peak live device bytes and graph counts in every
row, a 64 MiB device pool and 16–24 MiB of pinned staging memory. In #79
all tensor allocations via `cuMemAllocAsync` precede the first capture.
This check excludes internal library allocations and host buffers.
Every one of the 468 batch comparisons matched DeviceSession exactly.

A separate CUDA test uses widths four and two. Reusing a dead 48-byte
temporary for a 24-byte slice leaves room for a second I/O lane at a
192-byte budget. The test verifies three executables and fresh outputs
through repeated runs. This example illustrates capacity reuse beyond
what the uniform-width timing graph exercises.

The median paired change was +3.2% for construction and +1.0% for warm
execution. At 49 MiB, five extra processes per order gave median constructor
times of 36.022 and 36.132 ms (uniform and skew), down from 36.987 and
37.914 ms with a separate recorder per capture. Both remain above the
saved #78 values. The final warm medians across those processes were 3.671
and 4.323 ms, about 1% slower than #78. These runs do not establish a
throughput improvement.

Run `python3 benchmarks/performance/graph_buffers.py` for the final results.
Pass `benchmarks/performance/history/graph-pr79/reuse` for the initial
version with separate recorders. The [measurement metadata](history/graph-pr79/metadata.json)
identifies both revisions and the saved Nsight Systems archives. To collect
another run use the same procedure as #78 with the new report script.

## ClickHouse Granite inference

The [Granite comparison](clickhouse_llm/README.md) covers the SQL path
through `llm_generate_q8` and `tensorGraphEvaluate` at six prompt lengths. It records
prefill and decode rates, query duration, explicit GPU transfers and the
memory counters from #88. Run `python3 benchmarks/performance/clickhouse_llm/report.py`
to check the saved results and export CSV.

## Concurrent ClickHouse tensor queries

[PR #80](https://github.com/knoguchi/tensor-engine/pull/80) measures the
synchronous C API in an isolated GPU-enabled ClickHouse server on black.
Each local HTTP client keeps one request outstanding and immediately issues
the next after reading its response. The server uses one query thread per
request, a 1024-row block, an in-memory input table and a MergeTree weight
table. The query runs 32 successive Float32 products with a shared 512 × 512
identity matrix. Each row contains 512 copies of its row number. Every
response must sum the first output coordinate to 523776. The query cache is
off. This exercises the ordinary DeviceSession path used by
`tensorGraphEvaluate`.
The optional recorded GraphPipeline is not used.

Each client warms up with three requests before a barrier. Each concurrency
level runs for 12 seconds plus the final drain. QPS counts completed queries
over wall time including the drain. Latencies cover the full local HTTP
round trip in milliseconds, with nearest-rank percentiles. Client timestamps
verify the peak number of outstanding requests.

| Clients | Queries | QPS | Mean ms | p50 | p95 | p99 | Wait ms | Wait p95 | Held ms | Wait share | Lock busy | GPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5555 | 462.3 | 2.16 | 2.12 | 2.52 | 2.88 | 0.000036 | 0.000045 | 1.38 | 0.0% | 63.6% | 54.5% |
| 2 | 6998 | 582.4 | 3.43 | 3.39 | 3.71 | 4.52 | 0.589120 | 1.292369 | 1.39 | 17.2% | 80.8% | 68.1% |
| 4 | 7434 | 618.6 | 6.46 | 6.22 | 9.05 | 10.78 | 2.025671 | 4.193805 | 1.43 | 31.3% | 88.6% | 72.0% |
| 8 | 8309 | 691.2 | 11.57 | 11.36 | 15.32 | 18.41 | 4.454342 | 8.457747 | 1.40 | 38.5% | 96.5% | 80.2% |
| 16 | 7910 | 657.2 | 24.32 | 24.36 | 33.12 | 39.38 | 10.543996 | 21.106356 | 1.45 | 43.4% | 95.6% | 76.4% |
| 32 | 7861 | 651.7 | 49.00 | 49.23 | 60.18 | 70.41 | 22.333043 | 40.913902 | 1.50 | 45.6% | 97.5% | 79.2% |

Wait measures elapsed time around the graph's DEVICE mutex acquisition.
Held measures execution after acquiring the lock until just before release,
including transfers and synchronization. Other locks, including model
release, are outside these counters. The benchmark-only patch appends one
record after unlocking. That overhead is included in client latency.
There must be exactly one successful GPU graph call with 1024 rows per
measured query. The two logs have independent order. Wait share divides
total wait by total client latency. Lock busy divides summed execution
time under the lock by the duration of the run. GPU reports device-wide NVML utilization
sampled every 100 ms, dropping the first second at each level to limit
carryover. It measures time with kernels active and does not indicate
Tensor Core occupancy.

Throughput peaked at eight clients, 1.50 times the single-client rate.
At 32 clients p95 latency was 3.93 times the eight-client value while
throughput fell 5.7%. The graph critical section occupied 97.5% of elapsed
time and its mean duration was 1.50 ms. This is evidence of serialization.
It does not measure how much concurrent streams could improve throughput.
The graph lock accounts for 45.6% of total latency at 32 clients. The
remaining time includes execution and uninstrumented work such as query
setup, weight handling and other lock acquisitions. This is a single run
per level on one dense workload. Use it as a baseline for future scheduler
changes, not as a universal concurrency limit.

### Reproduce the ClickHouse baseline

Use an isolated directory on Linux with LLVM 22, CUDA, NVML and a complete
Ninja build of the GPU fork listed in the [run metadata](history/clickhouse-pr80/metadata.json).
The helper targets that specific Ninja layout and links a separate executable.
It renames the old Tensor Engine symbols on a private copy of the combined
Rust archive and links the instrumented static library. Use matching C headers.
Only apply the trace patch in a disposable checkout. The benchmark server
uses loopback port 18180 with a passwordless local user, so run it on a
trusted host with that port free and stop it immediately after measurement.

```sh
set -eu
src=$PWD
build=$HOME/p/ClickHouse-tensor-engine-gpu/build_gpu
work=$(mktemp -d)
cp "$src"/benchmarks/performance/clickhouse/*.* "$work/"
cd "$work"
git clone --quiet --no-hardlinks "$src" engine
git -C engine apply ../trace.patch
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
(cd engine && cargo build --release --locked -p tensor-engine --features cuda)
python3 relink.py "$build" engine/target/release/libtensor_engine.a
mkdir data
touch locks.csv
export TE_LOCK_TRACE=$PWD/locks.csv CLICKHOUSE_WATCHDOG_ENABLE=0
./clickhouse server --config-file="$PWD/server.xml" >server.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
curl --retry 30 --retry-connrefused --retry-delay 1 -fsS http://127.0.0.1:18180/ping
python3 -B measure.py pilot --setup --seconds 2 --levels 1 4
python3 -B measure.py results --seconds 12
python3 -B report.py results
```

Run `python3 -B benchmarks/performance/clickhouse/report.py` from this
repository to summarize the saved client timestamps, GPU lock timings and
utilization samples without a GPU.

## Operator costs for device placement

[PR #81](https://github.com/knoguchi/tensor-engine/pull/81) calibrates
single Float32 operations on black. The [cost table](history/costs-pr81/costs.json)
stores schema version 1, machine and software metadata, byte counts, CUDA
symbols and p50/p95 nanoseconds. Match the environment, dtype, layout and
execution mode before looking up `(op, rows, k, n)`. Each input row has
width k. MatMul has a shared k × n matrix. Add and Mul read two per-row
inputs. Sum reduces each row to one value. Softmax normalizes each row.

The sweep uses 1, 8, 64, 256, 1024 and 4096 rows, widths 64, 512 and
2048, and matrix shapes 64 × 64, 512 × 512, 512 × 2048 and 2048 × 512.
The 114 cases have three warmups each, 21 unprofiled measurements and 11
separate Nsight Systems measurements. Both processes ran on logical CPU 2.
CPU timings use direct single-threaded operations with unpacked weights
and preallocated output. Small non-product cases (up to 1024 elements)
average 64 calls per sample. Inputs are deterministic and reused. Each
GPU result is checked against the CPU with tolerance `1e-4 * (1 + abs(cpu))`.
The largest observed absolute difference was 1.20e-7 or less.

### Interpreting costs

- `wall_ns.cpu` measures the CPU operation. `wall_ns.total` measures
  synchronous input uploads, submission, completion and output download.
  Both exclude setup, checking and final buffer destruction. The GPU path
  includes allocating input and output device buffers through the backend.
- `wall_ns.resident` measures submission through completion with inputs
  already on device and output left there. It includes output allocation.
  `cached_weight` is a separate host-to-host MatMul measurement using a
  persistent device matrix. Only the activation and output cross the bus.
- `x_upload`, `rhs_upload` and `download` are blocking API times for pageable
  host buffers. Each includes its own synchronization. `submit` times
  enqueue. `finish` measures the following host wait including unfinished
  GPU work. `idle_sync` times a second finish on an already drained stream.
  The median idle fence across case medians was 0.221 µs.
- `device_ns` records kernel and DMA durations independently of host API
  times. A serial Nsight trace validates the direction, byte count and
  order of every transfer and kernel, including warmups. `cached_kernel`
  refers to the second MatMul run with resident weights.

Use one wall-time path per decision. Adding kernel time to `finish`, or
adding an idle fence to a blocking transfer, would count work twice.
For an asynchronous planner, model overlap separately using the device
durations. The table does not cover pinned memory, CPU packed matrices,
multiple simultaneous clients, graph replay or cold context initialization.

### Measurements on black

Median microseconds for 1024 rows of width 512. MatMul uses a 512 × 512
weight. H2D columns and D2H are blocking wall times. Kernel is GPU time.
Column medians are independent and may not sum to the median total.

| Operation | CPU | H2D X | H2D RHS | Kernel | Finish | D2H | Resident | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Add | 84.19 | 147.86 | 146.05 | 4.32 | 6.36 | 216.09 | 9.15 | 521.91 |
| Mul | 83.95 | 146.90 | 145.65 | 4.35 | 6.34 | 213.09 | 9.14 | 516.93 |
| Exp | 773.37 | 147.33 | — | 4.35 | 6.35 | 203.03 | 9.14 | 359.38 |
| Sum | 189.81 | 144.77 | — | 50.85 | 53.14 | 4.93 | 55.48 | 205.32 |
| Softmax | 1265.87 | 147.29 | — | 8.13 | 10.37 | 203.08 | 12.90 | 363.52 |
| MatMul | 3174.20 | 147.69 | 84.79 | 28.48 | 30.68 | 217.27 | 36.61 | 486.81 |

With full host transfers, neither Add nor Mul beat the CPU in any of the
18 tested shapes per operation. With resident data both beat the CPU in
9 of 18. For a 512 × 512 matrix at eight rows the CPU took 48.32 µs,
full transfers took 105.96 µs and weight reuse took 21.43 µs. For the same
matrix at one row the CPU took 7.99 µs and weight reuse took 14.21 µs.

### Reproduce the calibration

The [raw measurements](history/costs-pr81/samples.csv) and
[device intervals](history/costs-pr81/trace.csv) suffice for offline export.
Run `python3 -B benchmarks/performance/costs.py --output costs.json`.
To record another machine, create a fresh directory and update its metadata
with the actual environment, revision, sample counts and archive details.
The example takes the number of retained samples. The extractor expects the
recorded single-kernel implementation for each call and rejects extra events.

```sh
set -eu
cargo build --release --locked -p tensor-engine-cuda --example costs
p=target/release/examples/costs
d=$(mktemp -d)
cp benchmarks/performance/history/costs-pr81/metadata.json "$d/"
taskset -c 2 "$p" 21 > "$d/samples.csv"
nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite \
  -o "$d/ops" taskset -c 2 "$p" 11 > "$d/profile.log" 2>&1
# Update the metadata for this run before exporting.
python3 -B benchmarks/performance/costs.py "$d" --sqlite "$d/ops.sqlite" --output "$d/costs.json"
```

## Cost-based device placement

[PR #82](https://github.com/knoguchi/tensor-engine/pull/82) uses the
[saved #81 costs](history/costs-pr81/costs.json) on black. The converter
takes p50 CPU and resident device time per operation and shape. It groups
blocking transfer medians by direction and byte count and takes their
median. This includes the fences already in those measurements. No
additional kernel or synchronization times are added.

The matrix contains all 114 calibration shapes, plus three cases at each
of six row counts with width 512. The extra cases use a preloaded MatMul
weight, a preloaded MatMul followed by squaring and Softmax, and Add
followed by Softmax. Uncached MatMul supplies no content key. For preloaded
cases, the first warmup uses ordinary placement to seed the weight cache
when the budget permits it. The policy sees the actual retained weights.
A cold call that stays on CPU cannot populate the GPU cache on its own.

The benchmark compares the same resolved graphs and inputs on logical CPU 2.
CPU uses a zero budget. Unrestricted GPU uses the largest budget and asserts
every operation ran on CUDA. Legacy and cost each run at 16 and 128 MiB.
The second sweep reuses the budget-independent CPU and GPU controls. Each
measured mode has three warmups and eleven retained wall times including
planning, computation, transfers and final synchronization. A forwarding
device counts actual upload and download bytes without enabling per-node
synchronization. Every output is checked against CPU. The maximum observed
absolute error was at most 1.20e-7.

Each table row sums one median time and one pair of transfer counts per
case. Large cases dominate this equal-count comparison. It is a calibration
workload on one machine and does not predict ClickHouse throughput.

| Mode | Budget MiB | Sum ms | H2D MiB | D2H MiB | Total MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 0 | 279.269 | 0 | 0 | 0 |
| GPU | Unrestricted | 81.106 | 543.65 | 315.35 | 859.00 |
| Legacy | 16 | 217.183 | 182.65 | 99.33 | 281.99 |
| Cost | 16 | 210.962 | 135.61 | 84.63 | 220.24 |
| Legacy | 128 | 81.266 | 543.65 | 315.35 | 859.00 |
| Cost | 128 | 58.841 | 304.61 | 204.64 | 509.25 |

At 16 MiB the policy beat legacy time in 97 of 132 cases, saving 2.9%
of summed time and 21.9% of bytes. Large products that cannot fit still
run on CPU. At 128 MiB it won 100 cases, saving 27.6% and 40.7% respectively.
Planning adds overhead even when both policies choose the same placement.

Selected medians in microseconds at 16 MiB, width 512. Transfer totals
include both directions in KiB. All MatMul weights in this table are square.

| Operation | Rows | CPU | GPU | Legacy | Cost | Legacy KiB | Cost KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MatMul uncached | 8 | 64.46 | 111.33 | 111.12 | 65.25 | 1056 | 0 |
| MatMul preloaded | 8 | 52.16 | 26.15 | 26.08 | 26.64 | 32 | 32 |
| MatMul → square → Softmax | 8 | 60.93 | 30.77 | 30.02 | 31.94 | 32 | 32 |
| Add → Softmax | 64 | 83.02 | 52.72 | 52.38 | 42.92 | 384 | 256 |
| Add | 1024 | 83.16 | 548.82 | 555.16 | 90.48 | 6144 | 0 |
| Mul | 1024 | 81.88 | 549.50 | 547.27 | 84.36 | 6144 | 0 |
| Exp | 1024 | 752.68 | 424.19 | 424.63 | 426.47 | 4096 | 4096 |
| Sum | 1024 | 190.94 | 215.57 | 211.70 | 192.09 | 2052 | 0 |
| Softmax | 1024 | 1270.19 | 428.10 | 428.70 | 428.02 | 4096 | 4096 |

At eight rows the preloaded product, square and Softmax all stay on CUDA.
The intermediate tensors incur no host copies. At 64 rows, Add runs on CPU
and only its result is uploaded for Softmax. At 128 MiB the 4096-row
MatMul chain took 1524.43 µs versus 1488.19 µs with legacy placement.
This example shows a regression despite unchanged transfer counts.

Run `python3 -B benchmarks/performance/placement_report.py` to export the
[saved trials](history/placement-pr82/metadata.json) as per-case medians
and transfer counts. Reproduce the two sweeps in a fresh directory on black
with the following commands from the repository root.

```sh
set -eu
d=$(mktemp -d)
cargo build --release --locked -p tensor-engine-cuda --example placement
python3 -B benchmarks/performance/placement.py > "$d/table"
for budget in 16 128; do
  taskset -c 2 target/release/examples/placement "$budget" < "$d/table" > "$d/$budget.csv"
done
gzip -c "$d/16.csv" > "$d/samples.csv.gz"
gzip -c "$d/128.csv" > "$d/ample.csv.gz"
python3 -B benchmarks/performance/placement_report.py "$d"
```

## Placement under GPU memory pressure

Run `python3 -B benchmarks/performance/pressure.py` to export both policies
from the [black measurements](history/placement-pressure/metadata.json).
The report uses #82's saved timings and transfer counts for 132 cases at
each budget. A single instrumented call per case supplied missing peak and
eviction counters after checking that transfers and GPU op counts matched.
Times below sum the per-case medians. Traffic sums both directions and
peak is the maximum logical device storage including workspace.

| Budget MiB | #82 ms | New ms | Traffic MiB (both) | Peak MiB (both) |
|---:|---:|---:|---:|---:|
| 16 | 210.962 | 211.754 | 220.24 | 16 |
| 128 | 58.841 | 58.657 | 509.25 | 64 |

Neither sweep spilled or reloaded a tensor. To force overlapping lifetimes,
compute A = Softmax(x), B = y × y or Exp(y), C = Softmax(z), then
Softmax((A + C) + B). Each input has 512 Float32 columns. Both policies
ran these new cases with three warmups and eleven measured calls including
planning and host output. The table shows median time and total MiB copied.

| B | Rows | Budget MiB | #82 ms | New ms | #82 MiB | New MiB | Peak MiB (both) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mul | 1024 | 6 | 1.271 | 0.792 | 12 | 8 | 6 |
| Exp | 1024 | 6 | 1.195 | 1.200 | 12 | 12 | 6 |
| Mul | 4096 | 8 | 23.583 | 24.570 | 0 | 0 | 0 |
| Mul | 4096 | 16 | 13.415 | 13.768 | 48 | 48 | 16 |
| Mul | 4096 | 24 | 4.458 | 3.413 | 48 | 32 | 24 |
| Exp | 4096 | 24 | 4.426 | 4.470 | 48 | 48 | 24 |
| Mul | 4096 | 32 | 2.881 | 2.891 | 32 | 32 | 32 |

Only two of 54 cases changed traffic. With room for three tensors, moving
Mul to CPU saves one spill and one reload of 2 or 8 MiB each. Exp remains
on GPU because its estimated CPU penalty exceeds the copies. Smaller
budgets can still be slower. At 8 MiB the 4096-row case runs entirely on CPU.

To reproduce, use separate checkouts of the baseline and current commits
in the metadata. Run the following from each root with the same absolute
output directory and set `policy` to `baseline` or `current`.

```sh
set -eu
mkdir -p "$out/$policy"
cargo build --release --locked -p tensor-engine-cuda --example placement
python3 -B benchmarks/performance/placement.py > "$out/table"
sweep() {
  TE_PLACEMENT_SWEEP="$1" taskset -c 2 target/release/examples/placement "$2" < "$out/table" > "$out/tmp.csv"
  gzip -c "$out/tmp.csv" > "$out/$policy/$3-$2.csv.gz"
}
for n in 1 2 4 6 8 16 24 32 128; do sweep fork "$n" fork; done
mode=common
if [ "$policy" = baseline ]; then mode=peak; fi
for n in 16 128; do sweep "$mode" "$n" common; done
```

Run `python3 -B benchmarks/performance/pressure.py "$out"` from the
checkout containing this report after collecting both sets.

## Caller-owned CUDA graph buffers

[Saved measurements on black](history/device-io-pr87/metadata.json) cover
`te_model_execute_on_device` with two Float32 inputs, one output and 512
columns. Each time is the median of 31 batches of ten calls after ten warmups,
in µs per call including caller-stream synchronization. Setup, validation
and host transfers are outside the timer. A separate Nsight Systems capture
counts explicit device-to-device (D2D) copies for one warm call per case.
Kernel reads and writes still use device memory.

| Rows | Add before | Add after | Add → Softmax before | Add → Softmax after | D2D bytes before | D2D bytes after |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.994 | 6.822 | 17.160 | 9.157 | 6,144 | 0 |
| 128 | 14.456 | 7.138 | 17.941 | 9.856 | 786,432 | 0 |
| 1024 | 21.018 | 9.719 | 30.237 | 18.233 | 6,291,456 | 0 |
| 4096 | 51.836 | 18.212 | 99.944 | 46.076 | 25,165,824 | 0 |

Both graphs eliminated three D2D copies per call. The [first implementation](history/device-io-pr87/uncached.csv)
also eliminated the copies, but took 636.436 µs for Add → Softmax at 4096
rows. In a separate profile, `cuMemAllocAsync` averaged 564 µs near the end
of that loop. Retaining one private intermediate matching the output size
(up to 16 MiB) removed the repeated allocation. Views, duplicate outputs and
unaligned buffers may still need copies. These timings apply to the two
benchmarked graphs. They exclude ClickHouse and model inference.

Run `python3 benchmarks/performance/device_io.py` to compare the saved trials.
To reproduce, build the test executable in each checkout listed in the
metadata. Use an empty directory for each run. Set `P` to the absolute path
of the executable printed by Cargo and `report` to the absolute path of
`device_io.py` from the checkout containing the report.

```sh
cargo test --release --locked -p tensor-engine --features cuda --test model --no-run
TE_IO_BENCH=time taskset -c 2 "$P" device_io_sweep --ignored --nocapture >timing.log
TE_IO_BENCH=trace nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=repeat:8 --export=sqlite \
  -o trace "$P" device_io_sweep --ignored --nocapture
python3 "$report" --collect . >samples.csv
```

## Multi-row expression fusion

PR #94 compares the same CUDA DeviceSession with and without Expressions
on black (RTX 4070 Ti SUPER, driver 595.112.07, commit `12202ab`).
The [driver](../../tensor-engine-cuda/examples/budget/fusion.rs) runs
two Float32 graphs. Both start with `z = x + b` where a shared bias
broadcasts along the last dimension. Map computes `1 / sqrt(z * z)`.
Sum reduces `z * z` along the last axis of each logical row. The one-row
case is a control for pre-existing fusion.

Among 24 multi-row pairs, 20 had lower median latency with fusion. At
64 rows of width 1024, sum took 39.0 instead of 67.8 µs. At eight rows
of shape 3×17 the same graph took 21.7 instead of 17.8 µs. Lower launch
counts alone do not guarantee a speedup. Large map calls still transfer
an entire input and output. Their logical peak stays at two full tensors
plus bias because the ordinary path already releases intermediates after
their last use. For sum, fusion replaces one full tensor at the peak with
the much smaller reduced result. At 4,096 rows of width 1024 this saves
15.98 MiB.

The [timings](history/graph-pr94/fusion.csv) cover planning, uploads of
fresh input, execution, result download and synchronization under a 128 MiB
budget. Each policy keeps its own warm bias. The driver alternates order,
discards three warmups and retains 21 calls per case. Graph resolution,
cone discovery and CPU checks are outside the timer. Every output must
match CPU within 1e-5 times the larger of one and the absolute reference.
Peak bytes come from DeviceResources for the active session, including
the bias and workspace, excluding driver pools and other sessions.

A separate Nsight Systems pass records one cold call per case. The
[report script](fusion.py) groups CUDA kernel activities by result
download, checks output sizes and saves the [ordered kernel names](history/graph-pr94/kernels.csv).
In these graphs bias residency changes copies only. Each pair below
lists fusion off / on. A negative saving means fusion took longer.

| Graph | Shape | Rows | Median µs | Time saved | Launches | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| map | 3x17 | 1 | 19.931 / 21.690 | -8.8% | 4 / 1 | 476 / 476 |
| map | 3x17 | 8 | 20.304 / 21.997 | -8.3% | 4 / 1 | 3332 / 3332 |
| map | 3x17 | 64 | 31.400 / 25.887 | 17.6% | 4 / 1 | 26180 / 26180 |
| map | 3x17 | 512 | 42.641 / 36.171 | 15.2% | 4 / 1 | 208964 / 208964 |
| map | 3x17 | 4096 | 240.084 / 237.860 | 0.9% | 4 / 1 | 1671236 / 1671236 |
| sum | 3x17 | 1 | 17.603 / 21.554 | -22.4% | 3 / 1 | 476 / 284 |
| sum | 3x17 | 8 | 17.756 / 21.743 | -22.5% | 3 / 1 | 3332 / 1796 |
| sum | 3x17 | 64 | 26.744 / 22.463 | 16.0% | 3 / 1 | 26180 / 13892 |
| sum | 3x17 | 512 | 33.857 / 29.895 | 11.7% | 3 / 1 | 208964 / 110660 |
| sum | 3x17 | 4096 | 96.198 / 94.118 | 2.2% | 3 / 1 | 1671236 / 884804 |
| map | 1024 | 1 | 20.496 / 22.361 | -9.1% | 4 / 1 | 12288 / 12288 |
| map | 1024 | 8 | 28.396 / 23.807 | 16.2% | 4 / 1 | 69632 / 69632 |
| map | 1024 | 64 | 78.996 / 72.427 | 8.3% | 4 / 1 | 528384 / 528384 |
| map | 1024 | 512 | 438.645 / 439.245 | -0.1% | 4 / 1 | 4198400 / 4198400 |
| map | 1024 | 4096 | 3124.911 / 3103.526 | 0.7% | 4 / 1 | 33558528 / 33558528 |
| sum | 1024 | 1 | 34.188 / 21.855 | 36.1% | 3 / 1 | 12288 / 8196 |
| sum | 1024 | 8 | 36.148 / 23.831 | 34.1% | 3 / 1 | 69632 / 36896 |
| sum | 1024 | 64 | 67.764 / 38.997 | 42.5% | 3 / 1 | 528384 / 266496 |
| sum | 1024 | 512 | 268.609 / 173.963 | 35.2% | 3 / 1 | 4198400 / 2103296 |
| sum | 1024 | 4096 | 1764.559 / 1617.594 | 8.3% | 3 / 1 | 33558528 / 16797696 |
| map | 8x128 | 1 | 28.354 / 22.312 | 21.3% | 4 / 1 | 8704 / 8704 |
| map | 8x128 | 8 | 27.947 / 29.612 | -6.0% | 4 / 1 | 66048 / 66048 |
| map | 8x128 | 64 | 75.644 / 69.562 | 8.0% | 4 / 1 | 524800 / 524800 |
| map | 8x128 | 512 | 440.006 / 431.643 | 1.9% | 4 / 1 | 4194816 / 4194816 |
| map | 8x128 | 4096 | 3250.737 / 3224.139 | 0.8% | 4 / 1 | 33554944 / 33554944 |
| sum | 8x128 | 1 | 25.316 / 20.956 | 17.2% | 3 / 1 | 8704 / 4640 |
| sum | 8x128 | 8 | 28.911 / 24.655 | 14.7% | 3 / 1 | 66048 / 33536 |
| sum | 8x128 | 64 | 51.191 / 39.349 | 23.1% | 3 / 1 | 524800 / 264704 |
| sum | 8x128 | 512 | 182.060 / 177.201 | 2.7% | 3 / 1 | 4194816 / 2114048 |
| sum | 8x128 | 4096 | 1624.367 / 1583.209 | 2.5% | 3 / 1 | 33554944 / 16908800 |

Run `python3 benchmarks/performance/fusion.py` to validate the saved
data. For a fresh run, use a new output directory on a CUDA machine with
Nsight Systems installed.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
out=$(mktemp -d)
bin=target/release/examples/budget
taskset -c 2 "$bin" --fusion > "$out/fusion.csv"
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/kernels" \
    taskset -c 2 "$bin" --fusion-trace > "$out/trace.log" 2>&1
python3 benchmarks/performance/fusion.py "$out"
```

## CUDA MatMul epilogues

The [projection benchmark](../../tensor-engine-cuda/examples/budget/fusion.rs)
measures Float32 `z = XW + b` followed by sigmoid or SiLU on black (RTX 4070
Ti SUPER, driver 595.112.07). X has M rows, W has shape K×N, and b has N
elements. The three modes in each cell are in this order.

1. **Separate** runs the ordinary GEMV or cuBLAS product and the #94 fused
   expression for bias and activation.
2. **Fused** writes the activated result from a single GEMV or tiled GEMM.
3. **Auto** fuses when M ≤ 8 or K ≤ 64 and keeps the separate path otherwise.

A first sweep on the same device informed the Auto rule. This repeat at
`88f1bbe` rotates all three modes and uses the same shapes, so it does
not establish universal cutoffs. Auto fused 26 of 50 cases. All 26
reduced median time, with a median reduction of 13.2% across those cases.
Always fusing won 32 cases and lost 18. At 64 rows of 512×128 SiLU,
forced fusion took 84.741 µs versus 47.759 µs separate and 47.824 µs auto.
Timing variation between identical dispatches should not be attributed
to the selector.

Every fused call removed one launch. With W and b retained, separate
execution needs space for the larger of X plus one output or two outputs.
Fusion needs X and one output. Thus logical peak falls only when N exceeds K.
For 4,096 rows of 128×512, forcing fusion saved 6 MiB. Auto kept cuBLAS
there. Under Auto the largest saving in this sweep was 12 KiB. Peaks
exclude driver pools and the other modes' retained buffers.

The [3,150 samples](history/matmul-epilogue/epilogue.csv.gz) use three
warmups then 21 synchronous calls per mode with a 128 MiB session budget.
Wall times include planning, input upload, computation, output download and
synchronization. Construction, graph resolution and comparison with CPU
are outside the timer. The driver checks each result within 1e-5 times
the larger of one and the absolute reference. A separate Nsight Systems
pass records [kernel names](history/matmul-epilogue/kernels.csv) between
successive result downloads for one cold call per mode and shape. The
`fused` column encodes Separate as 0, Fused as 1 and Auto as 2.

| Activation | K×N | Rows | Median µs | Auto savings | Launches | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sigmoid | 64x64 | 1 | 24.765 / 13.902 / 13.975 | 43.6% | 2 / 1 / 1 | 17152 / 17152 / 17152 |
| sigmoid | 64x64 | 8 | 26.574 / 14.428 / 14.531 | 45.3% | 2 / 1 / 1 | 20736 / 20736 / 20736 |
| sigmoid | 64x64 | 64 | 31.659 / 27.549 / 27.471 | 13.2% | 2 / 1 / 1 | 49408 / 49408 / 49408 |
| sigmoid | 64x64 | 512 | 51.603 / 47.335 / 47.583 | 7.8% | 2 / 1 / 1 | 278784 / 278784 / 278784 |
| sigmoid | 64x64 | 4096 | 273.050 / 258.653 / 258.206 | 5.4% | 2 / 1 / 1 | 2113792 / 2113792 / 2113792 |
| silu | 64x64 | 1 | 24.456 / 13.738 / 13.753 | 43.8% | 2 / 1 / 1 | 17152 / 17152 / 17152 |
| silu | 64x64 | 8 | 26.145 / 14.201 / 14.119 | 46.0% | 2 / 1 / 1 | 20736 / 20736 / 20736 |
| silu | 64x64 | 64 | 30.069 / 26.026 / 25.847 | 14.0% | 2 / 1 / 1 | 49408 / 49408 / 49408 |
| silu | 64x64 | 512 | 51.579 / 47.744 / 47.206 | 8.5% | 2 / 1 / 1 | 278784 / 278784 / 278784 |
| silu | 64x64 | 4096 | 273.136 / 260.046 / 257.274 | 5.8% | 2 / 1 / 1 | 2113792 / 2113792 / 2113792 |
| sigmoid | 128x512 | 1 | 24.366 / 21.389 / 21.645 | 11.2% | 2 / 1 / 1 | 268288 / 266752 / 266752 |
| sigmoid | 128x512 | 8 | 28.880 / 24.669 / 24.751 | 14.3% | 2 / 1 / 1 | 296960 / 284672 / 284672 |
| sigmoid | 128x512 | 64 | 45.055 / 49.071 / 45.041 | 0.0% | 2 / 1 / 2 | 526336 / 428032 / 526336 |
| sigmoid | 128x512 | 512 | 206.888 / 199.761 / 206.602 | 0.1% | 2 / 1 / 2 | 2361344 / 1574912 / 2361344 |
| sigmoid | 128x512 | 4096 | 987.103 / 979.817 / 990.556 | -0.3% | 2 / 1 / 2 | 17041408 / 10749952 / 17041408 |
| silu | 128x512 | 1 | 24.785 / 21.869 / 21.965 | 11.4% | 2 / 1 / 1 | 268288 / 266752 / 266752 |
| silu | 128x512 | 8 | 29.249 / 25.058 / 24.923 | 14.8% | 2 / 1 / 1 | 296960 / 284672 / 284672 |
| silu | 128x512 | 64 | 45.059 / 48.912 / 44.749 | 0.7% | 2 / 1 / 2 | 526336 / 428032 / 526336 |
| silu | 128x512 | 512 | 205.562 / 198.042 / 204.375 | 0.6% | 2 / 1 / 2 | 2361344 / 1574912 / 2361344 |
| silu | 128x512 | 4096 | 989.447 / 981.139 / 992.728 | -0.3% | 2 / 1 / 2 | 17041408 / 10749952 / 17041408 |
| sigmoid | 512x128 | 1 | 24.689 / 21.552 / 21.618 | 12.4% | 2 / 1 / 1 | 265216 / 265216 / 265216 |
| sigmoid | 512x128 | 8 | 27.718 / 23.410 / 23.579 | 14.9% | 2 / 1 / 1 | 283136 / 283136 / 283136 |
| sigmoid | 512x128 | 64 | 49.722 / 86.852 / 49.700 | 0.0% | 2 / 1 / 2 | 426496 / 426496 / 426496 |
| sigmoid | 512x128 | 512 | 162.714 / 198.115 / 162.064 | 0.4% | 2 / 1 / 2 | 1573376 / 1573376 / 1573376 |
| sigmoid | 512x128 | 4096 | 814.077 / 834.312 / 815.149 | -0.1% | 2 / 1 / 2 | 10748416 / 10748416 / 10748416 |
| silu | 512x128 | 1 | 24.706 / 21.590 / 21.612 | 12.5% | 2 / 1 / 1 | 265216 / 265216 / 265216 |
| silu | 512x128 | 8 | 27.549 / 23.932 / 23.431 | 14.9% | 2 / 1 / 1 | 283136 / 283136 / 283136 |
| silu | 512x128 | 64 | 47.759 / 84.741 / 47.824 | -0.1% | 2 / 1 / 2 | 426496 / 426496 / 426496 |
| silu | 512x128 | 512 | 156.453 / 192.569 / 156.295 | 0.1% | 2 / 1 / 2 | 1573376 / 1573376 / 1573376 |
| silu | 512x128 | 4096 | 840.978 / 857.087 / 839.554 | 0.2% | 2 / 1 / 2 | 10748416 / 10748416 / 10748416 |
| sigmoid | 512x512 | 1 | 24.401 / 22.072 / 22.175 | 9.1% | 2 / 1 / 1 | 1054720 / 1054720 / 1054720 |
| sigmoid | 512x512 | 8 | 29.880 / 26.051 / 25.968 | 13.1% | 2 / 1 / 1 | 1083392 / 1083392 / 1083392 |
| sigmoid | 512x512 | 64 | 61.084 / 98.424 / 60.801 | 0.5% | 2 / 1 / 2 | 1312768 / 1312768 / 1312768 |
| sigmoid | 512x512 | 512 | 276.962 / 296.073 / 277.285 | -0.1% | 2 / 1 / 2 | 3147776 / 3147776 / 3147776 |
| sigmoid | 512x512 | 4096 | 1460.906 / 1479.948 / 1460.349 | 0.0% | 2 / 1 / 2 | 17827840 / 17827840 / 17827840 |
| silu | 512x512 | 1 | 25.165 / 22.157 / 22.097 | 12.2% | 2 / 1 / 1 | 1054720 / 1054720 / 1054720 |
| silu | 512x512 | 8 | 30.053 / 25.977 / 26.081 | 13.2% | 2 / 1 / 1 | 1083392 / 1083392 / 1083392 |
| silu | 512x512 | 64 | 58.684 / 95.977 / 54.730 | 6.7% | 2 / 1 / 2 | 1312768 / 1312768 / 1312768 |
| silu | 512x512 | 512 | 277.802 / 294.876 / 277.973 | -0.1% | 2 / 1 / 2 | 3147776 / 3147776 / 3147776 |
| silu | 512x512 | 4096 | 1462.407 / 1483.166 / 1468.553 | -0.4% | 2 / 1 / 2 | 17827840 / 17827840 / 17827840 |
| sigmoid | 127x255 | 1 | 24.561 / 21.262 / 21.382 | 12.9% | 2 / 1 / 1 | 132600 / 132088 / 132088 |
| sigmoid | 127x255 | 8 | 27.376 / 23.546 / 23.652 | 13.6% | 2 / 1 / 1 | 146880 / 142784 / 142784 |
| sigmoid | 127x255 | 64 | 39.625 / 43.660 / 39.465 | 0.4% | 2 / 1 / 2 | 261120 / 228352 / 261120 |
| sigmoid | 127x255 | 512 | 125.877 / 128.848 / 126.022 | -0.1% | 2 / 1 / 2 | 1175040 / 912896 / 1175040 |
| sigmoid | 127x255 | 4096 | 603.136 / 589.784 / 602.270 | 0.1% | 2 / 1 / 2 | 8486400 / 6389248 / 8486400 |
| silu | 127x255 | 1 | 24.517 / 21.373 / 21.395 | 12.7% | 2 / 1 / 1 | 132600 / 132088 / 132088 |
| silu | 127x255 | 8 | 27.848 / 23.472 / 23.748 | 14.7% | 2 / 1 / 1 | 146880 / 142784 / 142784 |
| silu | 127x255 | 64 | 40.128 / 44.089 / 40.038 | 0.2% | 2 / 1 / 2 | 261120 / 228352 / 261120 |
| silu | 127x255 | 512 | 125.937 / 128.639 / 126.524 | -0.5% | 2 / 1 / 2 | 1175040 / 912896 / 1175040 |
| silu | 127x255 | 4096 | 607.199 / 588.407 / 606.211 | 0.2% | 2 / 1 / 2 | 8486400 / 6389248 / 8486400 |

Run `python3 benchmarks/performance/epilogue.py` for the saved report.
To collect a new run on a CUDA machine with Nsight Systems, use the
following commands.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
out=$(mktemp -d)
bin=target/release/examples/budget
taskset -c 2 "$bin" --epilogue > "$out/epilogue.csv"
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/kernels" \
    taskset -c 2 "$bin" --epilogue-trace > "$out/trace.log" 2>&1
python3 benchmarks/performance/epilogue.py "$out"
```

## Run a release

Use a clean checkout on the same Linux host, with Python 3.10 or later,
Rust, nvcc, an NVIDIA driver and an idle GPU. Keep power settings and
background load stable. Run the profiles sequentially. Give each report
a fresh path outside the checkout so it survives branch changes.

```bash
suite=benchmarks/performance
out="$HOME/tensor-results/$(git rev-parse --short HEAD)"
python3 "$suite/run.py" smoke "$out/smoke.json"
python3 "$suite/run.py" release "$out/release.json.gz"
python3 "$suite/run.py" budget "$out/budget.json.gz"
python3 "$suite/run.py" residency "$out/residency.json.gz"
python3 "$suite/run.py" large "$out/large.json.gz"
python3 "$suite/compare.py" "$out/release.json.gz"
```

Use `--cpu-only` for Linux hosts without a GPU, except for `budget` and `residency`.
The [residency profile](../cuda-budget/README.md#weight-residency) separates
uncached calls, cold starts and cache reuse. Compare each phase across versions.
The smoke profile runs one warmup and three samples per condition.
Release, budget and residency use five warmups and 31 samples. Large uses one warmup
and five samples per tile. Use `--warmup` and `--repeats` for exploratory
runs outside the fixed budget and residency sweeps. Keep the defaults for release history.

For Granite, follow the [model requirements](../granite/README.md) and set
`MODEL` to the same GGUF file for every revision. Run prompts of 128 and
512 tokens with 128 decode steps. Keep each prompt length in a separate report.

```bash
for prompt in 128 512; do
    python3 benchmarks/granite/run.py "$MODEL" --prompt "$prompt" --decode 128 \
        --repeats 5 --output "$out/granite-$prompt.json"
done
```

## Compare versions

[run.py](run.py) records the Cargo version, Git revision, dirty flag,
toolchain, CPU, GPU, driver and raw samples. Archive each clean run with
the release tag. Store repeated runs in separate directories. For example,
set `old` and `new` to the result directories for v0.3.0 and v0.4.0.

```bash
python3 benchmarks/performance/compare.py "$old/release.json.gz" "$new/release.json.gz"
python3 benchmarks/performance/compare.py "$old/granite-128.json" "$new/granite-128.json"
```

[compare.py](compare.py) accepts any number of reports in chronological
order. It reports median latency, nearest-rank p95, payload bytes in both
directions and percentage change from the first median. Negative means
faster. It rejects different workload sets, sampling settings and hardware
identities recorded in the reports. Review toolchain changes and dirty
flags before interpreting a trend. Keep the benchmark protocol stable.
When changing the workload or timing boundary, start a new series and
rerun the previous revision with the new harness.

For Granite the table separates prompt latency from pooled single-token
latency. Also inspect tokens per second and top-1 disagreements in the
original JSON. A faster run with changed predictions needs review.

## Timing and release decisions

- Resolve graphs and generate deterministic inputs before timing. Check
  every output against the single-threaded CPU result outside the timer.
  Fail if an error exceeds `1e-5 × max(1, abs(reference))`.
- Time synchronous calls including allocation, weight upload, transfers
  and completion. Rotate the split order. The benchmark reuses the device
  and uploads weights on each call. Graph traffic comes from device calls.
  Direct product traffic uses the supplied input, weight and output sizes.
- Inspect traffic changes alongside latency. At fixed shapes, a smaller
  payload can explain a speedup. Review extra round trips even if compute
  time masks them. Short runs give noisy p95 estimates.
- As an initial review rule, investigate a median slowdown above 5% or
  a p95 increase above 10%. Repeat both revisions three times on the same
  host, alternating their order. Treat persistent changes as candidates
  for profiling. Shared CI runners check correctness only.

## Development baseline

The first snapshot uses commit `9c8ff86` with Cargo version 0.3.0 on an
Intel Core i7-14700KF and GeForce RTX 4070 Ti SUPER. This is a development
build. The following medians are milliseconds for M=768, K=N=1024.

| Case | CPU | GPU | CPU ⅓ + GPU ⅔ | CPU ⅔ + GPU ⅓ |
| --- | ---: | ---: | ---: | ---: |
| Direct | 9.675 | 1.536 | 5.224 | 10.291 |
| Pipeline | 10.140 | 1.748 | 8.975 | 9.045 |
| Int8 | 5.390 | 1.615 | 3.276 | 4.881 |
| Regression | 11.273 | 1.210 | 6.052 | 9.053 |

The GPU won all four cases at this shape. For the three-row 128 × 128
direct product, the CPU took 0.0018 ms and CUDA took 0.0198 ms.
Mixed placement adds scheduling overhead and still uploads the full weights.
Use the [release samples](history/0.3.0-dev-release.json.gz),
[budget samples](history/0.3.0-dev-budget.json.gz) and
[large samples](history/0.3.0-dev-large.json.gz) with the comparison script.

For the 17 GiB case, the median sum across 272 tiles was 1,318 ms on CPU,
1,330 ms on CUDA, 1,382 ms with one CPU row and 2,047 ms with two CPU
rows. Each CUDA placement still had to upload 17 GiB of weights. With
only three input rows the GPU had little work per transferred byte.

## Cost-based fusion

On black the largest savings came from avoiding CUDA altogether for small
batches. All 42 CPU choices beat the historical CUDA policy. Of the 38
remaining cases, ten changed the GPU kernel count. Six of those ten ran
faster. The other 28 kept the same GPU policy, so differences there include
host overhead and variation between runs.

| Saved policy | Faster | Median time saved across cases | CPU / separate / fused | Total launches | Largest logical peak in bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| #94 expressions enabled | 29/30 | 62.39% | 22 / 2 / 6 | 30 → 12 | 33,558,528 → 33,558,528 |
| #106 automatic epilogue | 38/50 | 3.38% | 20 / 16 / 14 | 74 → 46 | 17,827,840 → 17,827,840 |

The 512-row map on 3×17 illustrates the placement decision. Resident
fused execution took 7.459 µs, but the input upload and output download
added 35.852 µs. CPU calibration took 31.593 µs. The measured session
therefore ran on CPU and took 32.401 µs against 36.171 µs in #94.

The largest slowdown was 8.54% for 512 rows of 128×512 sigmoid. Fusion
saved one launch and 786,432 bytes. Its estimated resident advantage of
9.542 µs was small relative to 213.690 µs of estimated transfers.
These historical comparisons do not isolate causes of timing differences.
The two unfused sums increased peak bytes and launches. A tighter budget
can exclude that alternative.

### Measurement and reproduction

Use the same graphs, data and 128 MiB budget as the two historical sweeps.
The [calibration](history/fusion-cost/calibration.csv) uses two warmups
and medians of 11 calls for CPU, resident CUDA variants and blocking
copies. Upload times follow input order. For duplicate sizes the varying
input supplies the price. The separate projection keeps the #94 expression
kernel after MatMul. A separate expression uses ordinary operators.

Prime the shared weights once with the default CUDA policy to match the
historical warm cache. Exclude that call and three warmups. Each of the
[21 timed calls](history/fusion-cost/cost.csv.gz) per case includes
selection, planning, transfers and synchronization. Check every result
against CPU with tolerance 1e-5 times max(1, absolute reference).
A separate Nsight Systems run records [kernel names](history/fusion-cost/kernels.csv).
In that file 0 marks the prime and 1 the measured CUDA call. CPU calls
have no kernel or download. Count one measured call per shape. Peaks
include retained device weights even on CPU and exclude allocator pools.
The report shows the historical result first. Positive savings mean less time.

Run `python3 -B benchmarks/performance/fusion_cost.py` for the saved report.
To collect new samples, run the following commands on the target host.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
out=$(mktemp -d)
bin=target/release/examples/budget
# Retain only the original median-cost columns to exercise the #108 policy.
taskset -c 2 "$bin" --fusion-cost-calibrate | cut -d, -f1-10 > "$out/calibration.csv"
taskset -c 2 "$bin" --fusion-cost "$out/calibration.csv" > "$out/cost.csv"
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/kernels" \
    taskset -c 2 "$bin" --fusion-cost-trace "$out/calibration.csv" > "$out/trace.log" 2>&1
python3 -B benchmarks/performance/fusion_cost.py "$out"
```

| Graph | Shape | Rows | Plan | Median µs | Time saved | Launches | Peak bytes |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| map | 3x17 | 1 | Cpu | 21.690 / 1.623 | 92.52% | 1 / 0 | 476 / 68 |
| map | 3x17 | 8 | Cpu | 21.997 / 2.209 | 89.96% | 1 / 0 | 3332 / 68 |
| map | 3x17 | 64 | Cpu | 25.887 / 5.668 | 78.10% | 1 / 0 | 26180 / 68 |
| map | 3x17 | 512 | Cpu | 36.171 / 32.401 | 10.42% | 1 / 0 | 208964 / 68 |
| map | 3x17 | 4096 | Fused | 237.860 / 212.647 | 10.60% | 1 / 1 | 1671236 / 1671236 |
| sum | 3x17 | 1 | Cpu | 21.554 / 1.463 | 93.21% | 1 / 0 | 284 / 68 |
| sum | 3x17 | 8 | Cpu | 21.743 / 2.010 | 90.76% | 1 / 0 | 1796 / 68 |
| sum | 3x17 | 64 | Cpu | 22.463 / 4.835 | 78.48% | 1 / 0 | 13892 / 68 |
| sum | 3x17 | 512 | Cpu | 29.895 / 26.907 | 9.99% | 1 / 0 | 110660 / 68 |
| sum | 3x17 | 4096 | Separate | 94.118 / 96.955 | -3.01% | 1 / 3 | 884804 / 1671236 |
| map | 1024 | 1 | Cpu | 22.361 / 2.075 | 90.72% | 1 / 0 | 12288 / 4096 |
| map | 1024 | 8 | Cpu | 23.807 / 5.308 | 77.70% | 1 / 0 | 69632 / 4096 |
| map | 1024 | 64 | Cpu | 72.427 / 30.085 | 58.46% | 1 / 0 | 528384 / 4096 |
| map | 1024 | 512 | Fused | 439.245 / 416.737 | 5.12% | 1 / 1 | 4198400 / 4198400 |
| map | 1024 | 4096 | Fused | 3103.526 / 3055.217 | 1.56% | 1 / 1 | 33558528 / 33558528 |
| sum | 1024 | 1 | Cpu | 21.855 / 1.679 | 92.32% | 1 / 0 | 8196 / 4096 |
| sum | 1024 | 8 | Cpu | 23.831 / 3.637 | 84.74% | 1 / 0 | 36896 / 4096 |
| sum | 1024 | 64 | Cpu | 38.997 / 14.268 | 63.41% | 1 / 0 | 266496 / 4096 |
| sum | 1024 | 512 | Separate | 173.963 / 173.433 | 0.30% | 1 / 3 | 2103296 / 4198400 |
| sum | 1024 | 4096 | Fused | 1617.594 / 1098.977 | 32.06% | 1 / 1 | 16797696 / 16797696 |
| map | 8x128 | 1 | Cpu | 22.312 / 2.096 | 90.61% | 1 / 0 | 8704 / 512 |
| map | 8x128 | 8 | Cpu | 29.612 / 5.398 | 81.77% | 1 / 0 | 66048 / 512 |
| map | 8x128 | 64 | Cpu | 69.562 / 31.113 | 55.27% | 1 / 0 | 524800 / 512 |
| map | 8x128 | 512 | Cpu | 431.643 / 281.631 | 34.75% | 1 / 0 | 4194816 / 512 |
| map | 8x128 | 4096 | Fused | 3224.139 / 3043.857 | 5.59% | 1 / 1 | 33554944 / 33554944 |
| sum | 8x128 | 1 | Cpu | 20.956 / 1.730 | 91.74% | 1 / 0 | 4640 / 512 |
| sum | 8x128 | 8 | Cpu | 24.655 / 3.747 | 84.80% | 1 / 0 | 33536 / 512 |
| sum | 8x128 | 64 | Cpu | 39.349 / 15.198 | 61.38% | 1 / 0 | 264704 / 512 |
| sum | 8x128 | 512 | Cpu | 177.201 / 152.510 | 13.93% | 1 / 0 | 2114048 / 512 |
| sum | 8x128 | 4096 | Fused | 1583.209 / 1133.452 | 28.41% | 1 / 1 | 16908800 / 16908800 |
| sigmoid | 64x64 | 1 | Cpu | 13.975 / 3.053 | 78.15% | 1 / 0 | 17152 / 16640 |
| sigmoid | 64x64 | 8 | Cpu | 14.531 / 4.769 | 67.18% | 1 / 0 | 20736 / 16640 |
| sigmoid | 64x64 | 64 | Cpu | 27.471 / 11.758 | 57.20% | 1 / 0 | 49408 / 16640 |
| sigmoid | 64x64 | 512 | Fused | 47.583 / 49.980 | -5.04% | 1 / 1 | 278784 / 278784 |
| sigmoid | 64x64 | 4096 | Fused | 258.206 / 254.629 | 1.39% | 1 / 1 | 2113792 / 2113792 |
| silu | 64x64 | 1 | Cpu | 13.753 / 3.958 | 71.22% | 1 / 0 | 17152 / 16640 |
| silu | 64x64 | 8 | Cpu | 14.119 / 4.556 | 67.73% | 1 / 0 | 20736 / 16640 |
| silu | 64x64 | 64 | Cpu | 25.847 / 13.119 | 49.24% | 1 / 0 | 49408 / 16640 |
| silu | 64x64 | 512 | Fused | 47.206 / 49.845 | -5.59% | 1 / 1 | 278784 / 278784 |
| silu | 64x64 | 4096 | Fused | 257.274 / 254.272 | 1.17% | 1 / 1 | 2113792 / 2113792 |
| sigmoid | 128x512 | 1 | Cpu | 21.645 / 5.398 | 75.06% | 1 / 0 | 266752 / 264192 |
| sigmoid | 128x512 | 8 | Cpu | 24.751 / 20.552 | 16.96% | 1 / 0 | 284672 / 264192 |
| sigmoid | 128x512 | 64 | Separate | 45.041 / 47.448 | -5.34% | 2 / 2 | 526336 / 526336 |
| sigmoid | 128x512 | 512 | Fused | 206.602 / 224.240 | -8.54% | 2 / 1 | 2361344 / 1574912 |
| sigmoid | 128x512 | 4096 | Fused | 990.556 / 969.490 | 2.13% | 2 / 1 | 17041408 / 10749952 |
| silu | 128x512 | 1 | Cpu | 21.965 / 5.272 | 76.00% | 1 / 0 | 266752 / 264192 |
| silu | 128x512 | 8 | Cpu | 24.923 / 21.153 | 15.13% | 1 / 0 | 284672 / 264192 |
| silu | 128x512 | 64 | Separate | 44.749 / 45.537 | -1.76% | 2 / 2 | 526336 / 526336 |
| silu | 128x512 | 512 | Fused | 204.375 / 198.566 | 2.84% | 2 / 1 | 2361344 / 1574912 |
| silu | 128x512 | 4096 | Fused | 992.728 / 974.879 | 1.80% | 2 / 1 | 17041408 / 10749952 |
| sigmoid | 512x128 | 1 | Cpu | 21.618 / 4.783 | 77.87% | 1 / 0 | 265216 / 262656 |
| sigmoid | 512x128 | 8 | Cpu | 23.579 / 20.457 | 13.24% | 1 / 0 | 283136 / 262656 |
| sigmoid | 512x128 | 64 | Separate | 49.700 / 48.848 | 1.71% | 2 / 2 | 426496 / 426496 |
| sigmoid | 512x128 | 512 | Separate | 162.064 / 155.666 | 3.95% | 2 / 2 | 1573376 / 1573376 |
| sigmoid | 512x128 | 4096 | Separate | 815.149 / 809.232 | 0.73% | 2 / 2 | 10748416 / 10748416 |
| silu | 512x128 | 1 | Cpu | 21.612 / 6.526 | 69.80% | 1 / 0 | 265216 / 262656 |
| silu | 512x128 | 8 | Cpu | 23.431 / 21.032 | 10.24% | 1 / 0 | 283136 / 262656 |
| silu | 512x128 | 64 | Separate | 47.824 / 49.344 | -3.18% | 2 / 2 | 426496 / 426496 |
| silu | 512x128 | 512 | Separate | 156.295 / 155.700 | 0.38% | 2 / 2 | 1573376 / 1573376 |
| silu | 512x128 | 4096 | Separate | 839.554 / 809.611 | 3.57% | 2 / 2 | 10748416 / 10748416 |
| sigmoid | 512x512 | 1 | Cpu | 22.175 / 9.002 | 59.40% | 1 / 0 | 1054720 / 1050624 |
| sigmoid | 512x512 | 8 | Fused | 25.968 / 25.910 | 0.22% | 1 / 1 | 1083392 / 1083392 |
| sigmoid | 512x512 | 64 | Separate | 60.801 / 51.977 | 14.51% | 2 / 2 | 1312768 / 1312768 |
| sigmoid | 512x512 | 512 | Separate | 277.285 / 280.125 | -1.02% | 2 / 2 | 3147776 / 3147776 |
| sigmoid | 512x512 | 4096 | Separate | 1460.349 / 1451.513 | 0.61% | 2 / 2 | 17827840 / 17827840 |
| silu | 512x512 | 1 | Cpu | 22.097 / 9.711 | 56.05% | 1 / 0 | 1054720 / 1050624 |
| silu | 512x512 | 8 | Fused | 26.081 / 25.966 | 0.44% | 1 / 1 | 1083392 / 1083392 |
| silu | 512x512 | 64 | Separate | 54.730 / 59.111 | -8.00% | 2 / 2 | 1312768 / 1312768 |
| silu | 512x512 | 512 | Separate | 277.973 / 279.142 | -0.42% | 2 / 2 | 3147776 / 3147776 |
| silu | 512x512 | 4096 | Separate | 1468.553 / 1454.562 | 0.95% | 2 / 2 | 17827840 / 17827840 |
| sigmoid | 127x255 | 1 | Cpu | 21.382 / 4.204 | 80.34% | 1 / 0 | 132088 / 130560 |
| sigmoid | 127x255 | 8 | Cpu | 23.652 / 13.225 | 44.09% | 1 / 0 | 142784 / 130560 |
| sigmoid | 127x255 | 64 | Separate | 39.465 / 41.959 | -6.32% | 2 / 2 | 261120 / 261120 |
| sigmoid | 127x255 | 512 | Fused | 126.022 / 127.968 | -1.54% | 2 / 1 | 1175040 / 912896 |
| sigmoid | 127x255 | 4096 | Fused | 602.270 / 582.988 | 3.20% | 2 / 1 | 8486400 / 6389248 |
| silu | 127x255 | 1 | Cpu | 21.395 / 4.626 | 78.38% | 1 / 0 | 132088 / 130560 |
| silu | 127x255 | 8 | Cpu | 23.748 / 13.773 | 42.00% | 1 / 0 | 142784 / 130560 |
| silu | 127x255 | 64 | Separate | 40.038 / 37.756 | 5.70% | 2 / 2 | 261120 / 261120 |
| silu | 127x255 | 512 | Fused | 126.524 / 128.193 | -1.32% | 2 / 1 | 1175040 / 912896 |
| silu | 127x255 | 4096 | Fused | 606.211 / 582.918 | 3.84% | 2 / 1 | 8486400 / 6389248 |

## Fusion under measurement variability

The 512-row sigmoid with a 128×512 matrix took 194.861 µs on black.
The previous 8.54% slowdown versus #106 became a 5.68% saving. Each
sweep median (194.861, 197.988 and 194.477 µs) beat the saved 206.602 µs.
The paired trials favored fusion in 16 of 20 pairs by more than 5%.
Both #108 and this run used one fused kernel. The new rule kept that
choice. CUDA also skipped a redundant clearing pass on the initialized
1 MiB output. These measurements combine the changes and run-to-run
variation. They cannot attribute the speedup to the decision rule alone.

| Saved baseline | Faster | Median time saved per case | Launches | Highest logical device peak in bytes |
| --- | ---: | ---: | ---: | ---: |
| #106 projections | 43/50 | 5.47% | 74 → 48 | 17,827,840 → 17,827,840 |
| #108 projections | 38/50 | 1.92% | 46 → 48 | 17,827,840 → 17,827,840 |
| #108 expressions | 27/30 | 5.93% | 12 → 7 | 33,558,528 → 33,558,528 |
| #108 all | 65/80 | 4.31% | 58 → 55 | 33,558,528 → 33,558,528 |

The worst remaining difference versus #106 was 5.77% slower on 64-row
512×512 SiLU with the same two kernels. Versus #108 it was 14.04% slower
on one-row 512×512 sigmoid (9.002 → 10.266 µs), both on CPU. The new
guard applies to GPU choices only. The 4096-row 3×17 sum returned to one
kernel, reducing peak bytes from 1,671,236 to 884,804.

### Protocol

Use the [#108 setup](#cost-based-fusion) on the RTX 4070 Ti SUPER with
[paired calibration](history/fusion-variance/calibration.csv). Each pair
records separate and fused calls in ns, including transfers. Alternate
execution order, keep independent warm weight caches and discard four
warmup pairs. The challenger must beat the default by more than 5% in at
least 15 of 20 pairs. Default means expression fusion or #106 automatic
MatMul selection. This guard discounts occasional wins and small changes
in transfer-dominated calls. It applies when both device plans fit. CPU
still competes on estimated total cost.

For each case use the median of three independent 21-call medians with
the same calibration and CPU correctness checks. The
[first](history/fusion-variance/cost.csv.gz),
[second](history/fusion-variance/cost2.csv.gz) and
[third](history/fusion-variance/cost3.csv.gz) sweeps exclude profiling.
Count one measured call per case from a separate
[Nsight Systems trace](history/fusion-variance/kernels.csv).
Compare with saved #106 and #108 data only. Cases without a #106
counterpart show #108 and current values. Other columns with multiple
values show #106, #108 and current, in order. Wins count GPU challenger
successes even if CPU ultimately ran.

Run `python3 -B benchmarks/performance/fusion_variance.py` for the saved
report. To measure again on the target machine, use the following commands.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
out=$(mktemp -d)
bin=target/release/examples/budget
# Keep the GPU-pair fields for the #110 policy.
taskset -c 2 "$bin" --fusion-cost-calibrate | cut -d, -f1-12 > "$out/calibration.csv"
for i in "" 2 3; do
    taskset -c 2 "$bin" --fusion-cost "$out/calibration.csv" > "$out/cost$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/kernels" \
    taskset -c 2 "$bin" --fusion-cost-trace "$out/calibration.csv" > "$out/trace.log" 2>&1
python3 -B benchmarks/performance/fusion_variance.py "$out"
```

| Graph | Shape | Rows | Plan | Wins / 20 | Median µs | Saved vs #106 | Saved vs #108 | Launches | Peak bytes |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| map | 3x17 | 1 | Cpu | 13 | 1.623 / 1.382 | — | 14.85% | 0 / 0 | 68 / 68 |
| map | 3x17 | 8 | Cpu | 10 | 2.209 / 1.958 | — | 11.36% | 0 / 0 | 68 / 68 |
| map | 3x17 | 64 | Cpu | 10 | 5.668 / 5.372 | — | 5.22% | 0 / 0 | 68 / 68 |
| map | 3x17 | 512 | Cpu | 1 | 32.401 / 32.034 | — | 1.13% | 0 / 0 | 68 / 68 |
| map | 3x17 | 4096 | Fused | 0 | 212.647 / 214.601 | — | -0.92% | 1 / 1 | 1671236 / 1671236 |
| sum | 3x17 | 1 | Cpu | 13 | 1.463 / 1.268 | — | 13.33% | 0 / 0 | 68 / 68 |
| sum | 3x17 | 8 | Cpu | 14 | 2.010 / 1.788 | — | 11.04% | 0 / 0 | 68 / 68 |
| sum | 3x17 | 64 | Cpu | 3 | 4.835 / 4.684 | — | 3.12% | 0 / 0 | 68 / 68 |
| sum | 3x17 | 512 | Cpu | 0 | 26.907 / 26.706 | — | 0.75% | 0 / 0 | 68 / 68 |
| sum | 3x17 | 4096 | Fused | 0 | 96.955 / 92.270 | — | 4.83% | 3 / 1 | 1671236 / 884804 |
| map | 1024 | 1 | Cpu | 14 | 2.075 / 1.783 | — | 14.07% | 0 / 0 | 4096 / 4096 |
| map | 1024 | 8 | Cpu | 3 | 5.308 / 4.978 | — | 6.22% | 0 / 0 | 4096 / 4096 |
| map | 1024 | 64 | Cpu | 0 | 30.085 / 29.329 | — | 2.51% | 0 / 0 | 4096 / 4096 |
| map | 1024 | 512 | Fused | 0 | 416.737 / 385.609 | — | 7.47% | 1 / 1 | 4198400 / 4198400 |
| map | 1024 | 4096 | Fused | 0 | 3055.217 / 2505.243 | — | 18.00% | 1 / 1 | 33558528 / 33558528 |
| sum | 1024 | 1 | Cpu | 1 | 1.679 / 1.425 | — | 15.13% | 0 / 0 | 4096 / 4096 |
| sum | 1024 | 8 | Cpu | 0 | 3.637 / 3.326 | — | 8.55% | 0 / 0 | 4096 / 4096 |
| sum | 1024 | 64 | Cpu | 0 | 14.268 / 13.740 | — | 3.70% | 0 / 0 | 4096 / 4096 |
| sum | 1024 | 512 | Cpu | 0 | 173.433 / 149.751 | — | 13.65% | 3 / 0 | 4198400 / 4096 |
| sum | 1024 | 4096 | Fused | 0 | 1098.977 / 1096.909 | — | 0.19% | 1 / 1 | 16797696 / 16797696 |
| map | 8x128 | 1 | Cpu | 16 | 2.096 / 1.826 | — | 12.88% | 0 / 0 | 512 / 512 |
| map | 8x128 | 8 | Cpu | 13 | 5.398 / 5.093 | — | 5.65% | 0 / 0 | 512 / 512 |
| map | 8x128 | 64 | Cpu | 0 | 31.113 / 30.929 | — | 0.59% | 0 / 0 | 512 / 512 |
| map | 8x128 | 512 | Cpu | 0 | 281.631 / 284.085 | — | -0.87% | 0 / 0 | 512 / 512 |
| map | 8x128 | 4096 | Fused | 0 | 3043.857 / 2530.718 | — | 16.86% | 1 / 1 | 33554944 / 33554944 |
| sum | 8x128 | 1 | Cpu | 8 | 1.730 / 1.490 | — | 13.87% | 0 / 0 | 512 / 512 |
| sum | 8x128 | 8 | Cpu | 7 | 3.747 / 3.500 | — | 6.59% | 0 / 0 | 512 / 512 |
| sum | 8x128 | 64 | Cpu | 2 | 15.198 / 14.928 | — | 1.78% | 0 / 0 | 512 / 512 |
| sum | 8x128 | 512 | Cpu | 1 | 152.510 / 153.090 | — | -0.38% | 0 / 0 | 512 / 512 |
| sum | 8x128 | 4096 | Fused | 0 | 1133.452 / 1128.223 | — | 0.46% | 1 / 1 | 16908800 / 16908800 |
| sigmoid | 64x64 | 1 | Cpu | 0 | 13.975 / 3.053 / 2.480 | 82.25% | 18.77% | 1 / 0 / 0 | 17152 / 16640 / 16640 |
| sigmoid | 64x64 | 8 | Cpu | 0 | 14.531 / 4.769 / 3.768 | 74.07% | 20.99% | 1 / 0 / 0 | 20736 / 16640 / 16640 |
| sigmoid | 64x64 | 64 | Cpu | 0 | 27.471 / 11.758 / 11.274 | 58.96% | 4.12% | 1 / 0 / 0 | 49408 / 16640 / 16640 |
| sigmoid | 64x64 | 512 | Fused | 0 | 47.583 / 49.980 / 45.329 | 4.74% | 9.31% | 1 / 1 / 1 | 278784 / 278784 / 278784 |
| sigmoid | 64x64 | 4096 | Fused | 0 | 258.206 / 254.629 / 256.060 | 0.83% | -0.56% | 1 / 1 / 1 | 2113792 / 2113792 / 2113792 |
| silu | 64x64 | 1 | Cpu | 0 | 13.753 / 3.958 / 2.455 | 82.15% | 37.97% | 1 / 0 / 0 | 17152 / 16640 / 16640 |
| silu | 64x64 | 8 | Cpu | 0 | 14.119 / 4.556 / 4.192 | 70.31% | 7.99% | 1 / 0 / 0 | 20736 / 16640 / 16640 |
| silu | 64x64 | 64 | Cpu | 0 | 25.847 / 13.119 / 12.529 | 51.53% | 4.50% | 1 / 0 / 0 | 49408 / 16640 / 16640 |
| silu | 64x64 | 512 | Fused | 0 | 47.206 / 49.845 / 45.343 | 3.95% | 9.03% | 1 / 1 / 1 | 278784 / 278784 / 278784 |
| silu | 64x64 | 4096 | Fused | 0 | 257.274 / 254.272 / 256.229 | 0.41% | -0.77% | 1 / 1 / 1 | 2113792 / 2113792 / 2113792 |
| sigmoid | 128x512 | 1 | Cpu | 0 | 21.645 / 5.398 / 4.304 | 80.12% | 20.27% | 1 / 0 / 0 | 266752 / 264192 / 264192 |
| sigmoid | 128x512 | 8 | Cpu | 0 | 24.751 / 20.552 / 16.286 | 34.20% | 20.76% | 1 / 0 / 0 | 284672 / 264192 / 264192 |
| sigmoid | 128x512 | 64 | Separate | 0 | 45.041 / 47.448 / 45.293 | -0.56% | 4.54% | 2 / 2 / 2 | 526336 / 526336 / 526336 |
| sigmoid | 128x512 | 512 | Fused | 16 | 206.602 / 224.240 / 194.861 | 5.68% | 13.10% | 2 / 1 / 1 | 2361344 / 1574912 / 1574912 |
| sigmoid | 128x512 | 4096 | Fused | 20 | 990.556 / 969.490 / 887.234 | 10.43% | 8.48% | 2 / 1 / 1 | 17041408 / 10749952 / 10749952 |
| silu | 128x512 | 1 | Cpu | 0 | 21.965 / 5.272 / 4.579 | 79.15% | 13.14% | 1 / 0 / 0 | 266752 / 264192 / 264192 |
| silu | 128x512 | 8 | Cpu | 0 | 24.923 / 21.153 / 16.629 | 33.28% | 21.39% | 1 / 0 / 0 | 284672 / 264192 / 264192 |
| silu | 128x512 | 64 | Separate | 0 | 44.749 / 45.537 / 46.893 | -4.79% | -2.98% | 2 / 2 / 2 | 526336 / 526336 / 526336 |
| silu | 128x512 | 512 | Fused | 16 | 204.375 / 198.566 / 195.416 | 4.38% | 1.59% | 2 / 1 / 1 | 2361344 / 1574912 / 1574912 |
| silu | 128x512 | 4096 | Fused | 20 | 992.728 / 974.879 / 889.273 | 10.42% | 8.78% | 2 / 1 / 1 | 17041408 / 10749952 / 10749952 |
| sigmoid | 512x128 | 1 | Cpu | 0 | 21.618 / 4.783 / 5.040 | 76.69% | -5.37% | 1 / 0 / 0 | 265216 / 262656 / 262656 |
| sigmoid | 512x128 | 8 | Cpu | 0 | 23.579 / 20.457 / 15.684 | 33.48% | 23.33% | 1 / 0 / 0 | 283136 / 262656 / 262656 |
| sigmoid | 512x128 | 64 | Separate | 0 | 49.700 / 48.848 / 48.687 | 2.04% | 0.33% | 2 / 2 / 2 | 426496 / 426496 / 426496 |
| sigmoid | 512x128 | 512 | Separate | 0 | 162.064 / 155.666 / 154.000 | 4.98% | 1.07% | 2 / 2 / 2 | 1573376 / 1573376 / 1573376 |
| sigmoid | 512x128 | 4096 | Separate | 0 | 815.149 / 809.232 / 803.092 | 1.48% | 0.76% | 2 / 2 / 2 | 10748416 / 10748416 / 10748416 |
| silu | 512x128 | 1 | Cpu | 0 | 21.612 / 6.526 / 5.303 | 75.46% | 18.74% | 1 / 0 / 0 | 265216 / 262656 / 262656 |
| silu | 512x128 | 8 | Cpu | 0 | 23.431 / 21.032 / 15.649 | 33.21% | 25.59% | 1 / 0 / 0 | 283136 / 262656 / 262656 |
| silu | 512x128 | 64 | Separate | 0 | 47.824 / 49.344 / 49.045 | -2.55% | 0.61% | 2 / 2 / 2 | 426496 / 426496 / 426496 |
| silu | 512x128 | 512 | Separate | 0 | 156.295 / 155.700 / 154.882 | 0.90% | 0.53% | 2 / 2 / 2 | 1573376 / 1573376 / 1573376 |
| silu | 512x128 | 4096 | Separate | 0 | 839.554 / 809.611 / 802.219 | 4.45% | 0.91% | 2 / 2 / 2 | 10748416 / 10748416 / 10748416 |
| sigmoid | 512x512 | 1 | Cpu | 0 | 22.175 / 9.002 / 10.266 | 53.70% | -14.04% | 1 / 0 / 0 | 1054720 / 1050624 / 1050624 |
| sigmoid | 512x512 | 8 | Fused | 0 | 25.968 / 25.910 / 25.729 | 0.92% | 0.70% | 1 / 1 / 1 | 1083392 / 1083392 / 1083392 |
| sigmoid | 512x512 | 64 | Separate | 0 | 60.801 / 51.977 / 57.603 | 5.26% | -10.82% | 2 / 2 / 2 | 1312768 / 1312768 / 1312768 |
| sigmoid | 512x512 | 512 | Separate | 0 | 277.285 / 280.125 / 275.152 | 0.77% | 1.78% | 2 / 2 / 2 | 3147776 / 3147776 / 3147776 |
| sigmoid | 512x512 | 4096 | Separate | 0 | 1460.349 / 1451.513 / 1446.381 | 0.96% | 0.35% | 2 / 2 / 2 | 17827840 / 17827840 / 17827840 |
| silu | 512x512 | 1 | Cpu | 0 | 22.097 / 9.711 / 10.350 | 53.16% | -6.58% | 1 / 0 / 0 | 1054720 / 1050624 / 1050624 |
| silu | 512x512 | 8 | Fused | 0 | 26.081 / 25.966 / 25.771 | 1.19% | 0.75% | 1 / 1 / 1 | 1083392 / 1083392 / 1083392 |
| silu | 512x512 | 64 | Separate | 0 | 54.730 / 59.111 / 57.886 | -5.77% | 2.07% | 2 / 2 / 2 | 1312768 / 1312768 / 1312768 |
| silu | 512x512 | 512 | Separate | 1 | 277.973 / 279.142 / 275.917 | 0.74% | 1.16% | 2 / 2 / 2 | 3147776 / 3147776 / 3147776 |
| silu | 512x512 | 4096 | Separate | 0 | 1468.553 / 1454.562 / 1441.473 | 1.84% | 0.90% | 2 / 2 / 2 | 17827840 / 17827840 / 17827840 |
| sigmoid | 127x255 | 1 | Cpu | 1 | 21.382 / 4.204 / 4.516 | 78.88% | -7.42% | 1 / 0 / 0 | 132088 / 130560 / 130560 |
| sigmoid | 127x255 | 8 | Cpu | 0 | 23.652 / 13.225 / 12.723 | 46.21% | 3.80% | 1 / 0 / 0 | 142784 / 130560 / 130560 |
| sigmoid | 127x255 | 64 | Separate | 0 | 39.465 / 41.959 / 38.684 | 1.98% | 7.81% | 2 / 2 / 2 | 261120 / 261120 / 261120 |
| sigmoid | 127x255 | 512 | Separate | 2 | 126.022 / 127.968 / 129.758 | -2.96% | -1.40% | 2 / 1 / 2 | 1175040 / 912896 / 1175040 |
| sigmoid | 127x255 | 4096 | Fused | 20 | 602.270 / 582.988 / 552.315 | 8.29% | 5.26% | 2 / 1 / 1 | 8486400 / 6389248 / 6389248 |
| silu | 127x255 | 1 | Cpu | 0 | 21.395 / 4.626 / 4.789 | 77.62% | -3.52% | 1 / 0 / 0 | 132088 / 130560 / 130560 |
| silu | 127x255 | 8 | Cpu | 0 | 23.748 / 13.773 / 13.121 | 44.75% | 4.73% | 1 / 0 / 0 | 142784 / 130560 / 130560 |
| silu | 127x255 | 64 | Separate | 0 | 40.038 / 37.756 / 42.217 | -5.44% | -11.82% | 2 / 2 / 2 | 261120 / 261120 / 261120 |
| silu | 127x255 | 512 | Separate | 4 | 126.524 / 128.193 / 129.761 | -2.56% | -1.22% | 2 / 1 / 2 | 1175040 / 912896 / 1175040 |
| silu | 127x255 | 4096 | Fused | 16 | 606.211 / 582.918 / 553.363 | 8.72% | 5.07% | 2 / 1 / 1 | 8486400 / 6389248 / 6389248 |

## Placement under measurement variability

On black (Core i7-14700KF, RTX 4070 Ti SUPER), the 14.04% difference
between #108 and #110 for one-row 512×512 sigmoid was 1.264 µs. Both
selected CPU with zero launches. The saved #110 process medians fell into
two groups around 8.2 and 10.3 µs.

### Weight alignment experiment

A [controlled probe](../../tensor-engine-cuda/examples/placement_probe.rs)
held the data fixed and shifted the Float32 weight matrix within one allocation.
It rotated four offsets over 12 rounds, alternating direct CPU and
CPU-selected session calls on core 2. Each offset and method has 372 timed
calls after warmup. The table shows medians in µs from the
[#108 probe](history/placement-variance/probe108.csv.gz) and
[#110 probe](history/placement-variance/probe110.csv.gz).

| Weight address mod 64 | #108 direct | #110 direct | #108 session | #110 session |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 7.495 | 7.635 | 8.649 | 8.063 |
| 16 | 9.455 | 9.667 | 10.563 | 10.098 |
| 32 | 7.549 | 7.644 | 8.640 | 8.069 |
| 48 | 9.502 | 9.691 | 10.612 | 10.119 |

A 16-byte displacement from 32-byte alignment added roughly 2 µs even
on the direct CPU path. At each matching offset #110 had lower session
latency. Alignment alone can account for the magnitude of the historical
difference. Neither old sweep recorded addresses or concurrent server
load, so the exact cause of those individual samples remains uncertain.
The new three sweeps recorded 10.280, 8.309 and 10.765 µs at offsets
16, 32 and 16 respectively. All 20 calibration trials favored CPU on
this case. The runtime has no special rule for these dimensions.

To repeat the probe, copy the example into the same path in separate
checkouts of c69c795 and 2d6e6f5. Build each with
`cargo build --release --locked -p tensor-engine-cuda --example placement_probe`
and capture `taskset -c 2 target/release/examples/placement_probe` as CSV.
Method 0 is direct and method 1 is the session with a forced CPU price.

### Placement results

Use the [interleaved rule](../../tensor-engine-runtime/docs/memory-management.md#interleaved-cpu-and-gpu-calibration)
with the previous GPU preference from #110. The CPU runs before or after
the GPU pair, balanced independently of which GPU variant goes first.
The calibration keeps 20 rounds after four warmups. Calls with cached
weights require at least 15 GPU wins exceeding 5% to leave CPU.

On the same fresh calibration the #110 median estimate would pick GPU
for the 512-row 8×128 sum. Only three of 20 rounds cleared the threshold,
so the new rule retained CPU. This was the sole device decision difference
on that calibration. The saved #110 run had also selected CPU. All 80
final plans matched the historical #110 plans.

| Saved policy | Faster cases | Median time saved | Total launches | Highest logical device peak in bytes |
| --- | ---: | ---: | ---: | ---: |
| #108 | 58/80 | 2.78% | 58 → 55 | 33,558,528 → 33,558,528 |
| #110 | 37/80 | −0.35% | 55 → 55 | 33,558,528 → 33,558,528 |

The largest slowdowns were 20.90% against #108 for the 512-row 8×128
sum and 27.62% against #110 for eight-row 512×128 SiLU. Both stayed on
CPU. The comparison includes run-to-run variation. An initial sweep from
the [default GPU policy](history/placement-variance/unseeded/calibration.csv)
used 58 launches. Reusing the previous GPU preference with the same new
trials avoided three extra launches. Both sweeps are saved.

### Reproduction

Use `python3 -B benchmarks/performance/placement_variance.py` for the
[stored calibration](history/placement-variance/calibration.csv),
[three](history/placement-variance/cost.csv.gz)
[timing](history/placement-variance/cost2.csv.gz)
[sweeps](history/placement-variance/cost3.csv.gz) and
[Nsight kernel names](history/placement-variance/kernels.csv).
Each result is the median of three 21-call medians. The historical
#108 data has one 21-call sweep. Launches count one call per case.
Shared address offsets are bytes modulo 64 for the first shared input.
Use the following commands for a new measurement with the saved GPU
incumbent. Omit the seeding step and use the raw calibration file directly
to start from the default GPU policy.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
out=$(mktemp -d)
bin=target/release/examples/budget
taskset -c 2 "$bin" --fusion-cost-calibrate > "$out/raw.csv"
python3 -B benchmarks/performance/placement_variance.py --seed "$out/raw.csv" \
    benchmarks/performance/history/fusion-variance/calibration.csv > "$out/calibration.csv"
for i in "" 2 3; do
    taskset -c 2 "$bin" --fusion-cost "$out/calibration.csv" > "$out/cost$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/kernels" \
    taskset -c 2 "$bin" --fusion-cost-trace "$out/calibration.csv" > "$out/trace.log" 2>&1
python3 -B benchmarks/performance/placement_variance.py "$out"
```

Values appear in order of #108, #110 and the current policy.

| Graph | Shape | Rows | Plan | GPU wins / 20 | Median µs | Saved vs #108 | Saved vs #110 | Launches | Peak bytes |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| map | 3x17 | 1 | Cpu | 0 | 1.623 / 1.382 / 1.334 | 17.81% | 3.47% | 0 / 0 / 0 | 68 / 68 / 68 |
| map | 3x17 | 8 | Cpu | 0 | 2.209 / 1.958 / 1.941 | 12.13% | 0.87% | 0 / 0 / 0 | 68 / 68 / 68 |
| map | 3x17 | 64 | Cpu | 0 | 5.668 / 5.372 / 5.347 | 5.66% | 0.47% | 0 / 0 / 0 | 68 / 68 / 68 |
| map | 3x17 | 512 | Cpu | 0 | 32.401 / 32.034 / 31.937 | 1.43% | 0.30% | 0 / 0 / 0 | 68 / 68 / 68 |
| map | 3x17 | 4096 | Fused | 20 | 212.647 / 214.601 / 200.830 | 5.56% | 6.42% | 1 / 1 / 1 | 1671236 / 1671236 / 1671236 |
| sum | 3x17 | 1 | Cpu | 0 | 1.463 / 1.268 / 1.243 | 15.04% | 1.97% | 0 / 0 / 0 | 68 / 68 / 68 |
| sum | 3x17 | 8 | Cpu | 0 | 2.010 / 1.788 / 1.762 | 12.34% | 1.45% | 0 / 0 / 0 | 68 / 68 / 68 |
| sum | 3x17 | 64 | Cpu | 0 | 4.835 / 4.684 / 4.626 | 4.32% | 1.24% | 0 / 0 / 0 | 68 / 68 / 68 |
| sum | 3x17 | 512 | Cpu | 0 | 26.907 / 26.706 / 26.646 | 0.97% | 0.22% | 0 / 0 / 0 | 68 / 68 / 68 |
| sum | 3x17 | 4096 | Fused | 20 | 96.955 / 92.270 / 92.885 | 4.20% | -0.67% | 3 / 1 / 1 | 1671236 / 884804 / 884804 |
| map | 1024 | 1 | Cpu | 0 | 2.075 / 1.783 / 1.777 | 14.36% | 0.34% | 0 / 0 / 0 | 4096 / 4096 / 4096 |
| map | 1024 | 8 | Cpu | 0 | 5.308 / 4.978 / 4.968 | 6.41% | 0.20% | 0 / 0 / 0 | 4096 / 4096 / 4096 |
| map | 1024 | 64 | Cpu | 0 | 30.085 / 29.329 / 29.944 | 0.47% | -2.10% | 0 / 0 / 0 | 4096 / 4096 / 4096 |
| map | 1024 | 512 | Fused | 20 | 416.737 / 385.609 / 372.364 | 10.65% | 3.43% | 1 / 1 / 1 | 4198400 / 4198400 / 4198400 |
| map | 1024 | 4096 | Fused | 20 | 3055.217 / 2505.243 / 2504.340 | 18.03% | 0.04% | 1 / 1 / 1 | 33558528 / 33558528 / 33558528 |
| sum | 1024 | 1 | Cpu | 0 | 1.679 / 1.425 / 1.648 | 1.85% | -15.65% | 0 / 0 / 0 | 4096 / 4096 / 4096 |
| sum | 1024 | 8 | Cpu | 0 | 3.637 / 3.326 / 2.903 | 20.18% | 12.72% | 0 / 0 / 0 | 4096 / 4096 / 4096 |
| sum | 1024 | 64 | Cpu | 0 | 14.268 / 13.740 / 13.846 | 2.96% | -0.77% | 0 / 0 / 0 | 4096 / 4096 / 4096 |
| sum | 1024 | 512 | Cpu | 0 | 173.433 / 149.751 / 151.781 | 12.48% | -1.36% | 3 / 0 / 0 | 4198400 / 4096 / 4096 |
| sum | 1024 | 4096 | Fused | 20 | 1098.977 / 1096.909 / 1098.637 | 0.03% | -0.16% | 1 / 1 / 1 | 16797696 / 16797696 / 16797696 |
| map | 8x128 | 1 | Cpu | 0 | 2.096 / 1.826 / 1.797 | 14.27% | 1.59% | 0 / 0 / 0 | 512 / 512 / 512 |
| map | 8x128 | 8 | Cpu | 0 | 5.398 / 5.093 / 5.039 | 6.65% | 1.06% | 0 / 0 / 0 | 512 / 512 / 512 |
| map | 8x128 | 64 | Cpu | 0 | 31.113 / 30.929 / 31.135 | -0.07% | -0.67% | 0 / 0 / 0 | 512 / 512 / 512 |
| map | 8x128 | 512 | Cpu | 0 | 281.631 / 284.085 / 281.781 | -0.05% | 0.81% | 0 / 0 / 0 | 512 / 512 / 512 |
| map | 8x128 | 4096 | Fused | 20 | 3043.857 / 2530.718 / 2520.947 | 17.18% | 0.39% | 1 / 1 / 1 | 33554944 / 33554944 / 33554944 |
| sum | 8x128 | 1 | Cpu | 0 | 1.730 / 1.490 / 1.685 | 2.60% | -13.09% | 0 / 0 / 0 | 512 / 512 / 512 |
| sum | 8x128 | 8 | Cpu | 0 | 3.747 / 3.500 / 2.970 | 20.74% | 15.14% | 0 / 0 / 0 | 512 / 512 / 512 |
| sum | 8x128 | 64 | Cpu | 0 | 15.198 / 14.928 / 14.823 | 2.47% | 0.70% | 0 / 0 / 0 | 512 / 512 / 512 |
| sum | 8x128 | 512 | Cpu | 3 | 152.510 / 153.090 / 184.391 | -20.90% | -20.45% | 0 / 0 / 0 | 512 / 512 / 512 |
| sum | 8x128 | 4096 | Fused | 20 | 1133.452 / 1128.223 / 1133.179 | 0.02% | -0.44% | 1 / 1 / 1 | 16908800 / 16908800 / 16908800 |
| sigmoid | 64x64 | 1 | Cpu | 0 | 3.053 / 2.480 / 2.434 | 20.28% | 1.85% | 0 / 0 / 0 | 16640 / 16640 / 16640 |
| sigmoid | 64x64 | 8 | Cpu | 0 | 4.769 / 3.768 / 3.530 | 25.98% | 6.32% | 0 / 0 / 0 | 16640 / 16640 / 16640 |
| sigmoid | 64x64 | 64 | Cpu | 0 | 11.758 / 11.274 / 11.241 | 4.40% | 0.29% | 0 / 0 / 0 | 16640 / 16640 / 16640 |
| sigmoid | 64x64 | 512 | Fused | 20 | 49.980 / 45.329 / 45.482 | 9.00% | -0.34% | 1 / 1 / 1 | 278784 / 278784 / 278784 |
| sigmoid | 64x64 | 4096 | Fused | 20 | 254.629 / 256.060 / 242.931 | 4.59% | 5.13% | 1 / 1 / 1 | 2113792 / 2113792 / 2113792 |
| silu | 64x64 | 1 | Cpu | 0 | 3.958 / 2.455 / 3.022 | 23.65% | -23.10% | 0 / 0 / 0 | 16640 / 16640 / 16640 |
| silu | 64x64 | 8 | Cpu | 0 | 4.556 / 4.192 / 4.231 | 7.13% | -0.93% | 0 / 0 / 0 | 16640 / 16640 / 16640 |
| silu | 64x64 | 64 | Cpu | 0 | 13.119 / 12.529 / 12.444 | 5.15% | 0.68% | 0 / 0 / 0 | 16640 / 16640 / 16640 |
| silu | 64x64 | 512 | Fused | 19 | 49.845 / 45.343 / 45.092 | 9.54% | 0.55% | 1 / 1 / 1 | 278784 / 278784 / 278784 |
| silu | 64x64 | 4096 | Fused | 20 | 254.272 / 256.229 / 244.227 | 3.95% | 4.68% | 1 / 1 / 1 | 2113792 / 2113792 / 2113792 |
| sigmoid | 128x512 | 1 | Cpu | 0 | 5.398 / 4.304 / 5.469 | -1.32% | -27.07% | 0 / 0 / 0 | 264192 / 264192 / 264192 |
| sigmoid | 128x512 | 8 | Cpu | 0 | 20.552 / 16.286 / 20.254 | 1.45% | -24.36% | 0 / 0 / 0 | 264192 / 264192 / 264192 |
| sigmoid | 128x512 | 64 | Separate | 20 | 47.448 / 45.293 / 47.677 | -0.48% | -5.26% | 2 / 2 / 2 | 526336 / 526336 / 526336 |
| sigmoid | 128x512 | 512 | Fused | 20 | 224.240 / 194.861 / 196.571 | 12.34% | -0.88% | 1 / 1 / 1 | 1574912 / 1574912 / 1574912 |
| sigmoid | 128x512 | 4096 | Fused | 20 | 969.490 / 887.234 / 932.336 | 3.83% | -5.08% | 1 / 1 / 1 | 10749952 / 10749952 / 10749952 |
| silu | 128x512 | 1 | Cpu | 0 | 5.272 / 4.579 / 5.112 | 3.03% | -11.64% | 0 / 0 / 0 | 264192 / 264192 / 264192 |
| silu | 128x512 | 8 | Cpu | 0 | 21.153 / 16.629 / 20.897 | 1.21% | -25.67% | 0 / 0 / 0 | 264192 / 264192 / 264192 |
| silu | 128x512 | 64 | Separate | 20 | 45.537 / 46.893 / 44.501 | 2.28% | 5.10% | 2 / 2 / 2 | 526336 / 526336 / 526336 |
| silu | 128x512 | 512 | Fused | 20 | 198.566 / 195.416 / 212.431 | -6.98% | -8.71% | 1 / 1 / 1 | 1574912 / 1574912 / 1574912 |
| silu | 128x512 | 4096 | Fused | 20 | 974.879 / 889.273 / 933.449 | 4.25% | -4.97% | 1 / 1 / 1 | 10749952 / 10749952 / 10749952 |
| sigmoid | 512x128 | 1 | Cpu | 0 | 4.783 / 5.040 / 4.248 | 11.19% | 15.71% | 0 / 0 / 0 | 262656 / 262656 / 262656 |
| sigmoid | 512x128 | 8 | Cpu | 0 | 20.457 / 15.684 / 19.978 | 2.34% | -27.38% | 0 / 0 / 0 | 262656 / 262656 / 262656 |
| sigmoid | 512x128 | 64 | Separate | 20 | 48.848 / 48.687 / 49.728 | -1.80% | -2.14% | 2 / 2 / 2 | 426496 / 426496 / 426496 |
| sigmoid | 512x128 | 512 | Separate | 20 | 155.666 / 154.000 / 159.624 | -2.54% | -3.65% | 2 / 2 / 2 | 1573376 / 1573376 / 1573376 |
| sigmoid | 512x128 | 4096 | Separate | 20 | 809.232 / 803.092 / 823.064 | -1.71% | -2.49% | 2 / 2 / 2 | 10748416 / 10748416 / 10748416 |
| silu | 512x128 | 1 | Cpu | 0 | 6.526 / 5.303 / 4.489 | 31.21% | 15.35% | 0 / 0 / 0 | 262656 / 262656 / 262656 |
| silu | 512x128 | 8 | Cpu | 0 | 21.032 / 15.649 / 19.971 | 5.04% | -27.62% | 0 / 0 / 0 | 262656 / 262656 / 262656 |
| silu | 512x128 | 64 | Separate | 20 | 49.344 / 49.045 / 50.111 | -1.55% | -2.17% | 2 / 2 / 2 | 426496 / 426496 / 426496 |
| silu | 512x128 | 512 | Separate | 20 | 155.700 / 154.882 / 160.051 | -2.79% | -3.34% | 2 / 2 / 2 | 1573376 / 1573376 / 1573376 |
| silu | 512x128 | 4096 | Separate | 20 | 809.611 / 802.219 / 816.921 | -0.90% | -1.83% | 2 / 2 / 2 | 10748416 / 10748416 / 10748416 |
| sigmoid | 512x512 | 1 | Cpu | 0 | 9.002 / 10.266 / 10.280 | -14.20% | -0.14% | 0 / 0 / 0 | 1050624 / 1050624 / 1050624 |
| sigmoid | 512x512 | 8 | Fused | 20 | 25.910 / 25.729 / 25.867 | 0.17% | -0.54% | 1 / 1 / 1 | 1083392 / 1083392 / 1083392 |
| sigmoid | 512x512 | 64 | Separate | 20 | 51.977 / 57.603 / 60.465 | -16.33% | -4.97% | 2 / 2 / 2 | 1312768 / 1312768 / 1312768 |
| sigmoid | 512x512 | 512 | Separate | 20 | 280.125 / 275.152 / 274.321 | 2.07% | 0.30% | 2 / 2 / 2 | 3147776 / 3147776 / 3147776 |
| sigmoid | 512x512 | 4096 | Separate | 20 | 1451.513 / 1446.381 / 1451.634 | -0.01% | -0.36% | 2 / 2 / 2 | 17827840 / 17827840 / 17827840 |
| silu | 512x512 | 1 | Cpu | 0 | 9.711 / 10.350 / 10.501 | -8.14% | -1.46% | 0 / 0 / 0 | 1050624 / 1050624 / 1050624 |
| silu | 512x512 | 8 | Fused | 20 | 25.966 / 25.771 / 26.266 | -1.16% | -1.92% | 1 / 1 / 1 | 1083392 / 1083392 / 1083392 |
| silu | 512x512 | 64 | Separate | 20 | 59.111 / 57.886 / 60.777 | -2.82% | -4.99% | 2 / 2 / 2 | 1312768 / 1312768 / 1312768 |
| silu | 512x512 | 512 | Separate | 20 | 279.142 / 275.917 / 273.629 | 1.97% | 0.83% | 2 / 2 / 2 | 3147776 / 3147776 / 3147776 |
| silu | 512x512 | 4096 | Separate | 20 | 1454.562 / 1441.473 / 1466.635 | -0.83% | -1.75% | 2 / 2 / 2 | 17827840 / 17827840 / 17827840 |
| sigmoid | 127x255 | 1 | Cpu | 0 | 4.204 / 4.516 / 3.599 | 14.39% | 20.31% | 0 / 0 / 0 | 130560 / 130560 / 130560 |
| sigmoid | 127x255 | 8 | Cpu | 0 | 13.225 / 12.723 / 12.658 | 4.29% | 0.51% | 0 / 0 / 0 | 130560 / 130560 / 130560 |
| sigmoid | 127x255 | 64 | Separate | 20 | 41.959 / 38.684 / 39.283 | 6.38% | -1.55% | 2 / 2 / 2 | 261120 / 261120 / 261120 |
| sigmoid | 127x255 | 512 | Separate | 20 | 127.968 / 129.758 / 143.980 | -12.51% | -10.96% | 1 / 2 / 2 | 912896 / 1175040 / 1175040 |
| sigmoid | 127x255 | 4096 | Fused | 20 | 582.988 / 552.315 / 575.567 | 1.27% | -4.21% | 1 / 1 / 1 | 6389248 / 6389248 / 6389248 |
| silu | 127x255 | 1 | Cpu | 0 | 4.626 / 4.789 / 4.783 | -3.39% | 0.13% | 0 / 0 / 0 | 130560 / 130560 / 130560 |
| silu | 127x255 | 8 | Cpu | 0 | 13.773 / 13.121 / 12.987 | 5.71% | 1.02% | 0 / 0 / 0 | 130560 / 130560 / 130560 |
| silu | 127x255 | 64 | Separate | 20 | 37.756 / 42.217 / 36.969 | 2.08% | 12.43% | 2 / 2 / 2 | 261120 / 261120 / 261120 |
| silu | 127x255 | 512 | Separate | 20 | 128.193 / 129.761 / 143.074 | -11.61% | -10.26% | 1 / 2 / 2 | 912896 / 1175040 / 1175040 |
| silu | 127x255 | 4096 | Fused | 20 | 582.918 / 553.363 / 574.129 | 1.51% | -3.75% | 1 / 1 / 1 | 6389248 / 6389248 / 6389248 |

## Fusion in branched graphs

On black (RTX 4070 Ti SUPER), the region model changed five of 50
plans. Each changed plan fused the left projection and kept the right
product separate. Those calls took 5.64% to 8.66% less time. Across
all cases the median change was **0.51% slower**. Eleven cases were
faster overall. The largest slowdown was 10.36% on the 64-row 128×512
join with unchanged kernels. The timings include model lookup and
planning as well as run-to-run variation.

| Graph | Changed | Median time saved | Launches | H2D bytes | D2H bytes | Largest device peak in bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fork | 2/25 | −0.55% | 99 → 99 | 25,146,332 | 33,534,684 | 26,349,824 |
| Join | 3/25 | −0.46% | 174 → 173 | 25,146,332 | 27,543,004 | 27,269,120 |
| Both | 5/50 | −0.51% | 273 → 272 | 50,292,664 | 61,077,688 | 27,269,120 |

The 512-row 128×512 fork saved 5.64% and reduced peak logical bytes from
2,657,024 to 1,739,520. Both 64-row 64×64 cases improved despite launching
one more kernel. Neither the largest peak nor the transfer volumes changed.
The table sums one warm call per case. Peak excludes allocator pools and
driver memory.

### Graphs and protocol

A shared Float32 shift is added to each K-vector once. Both branches
read that intermediate. The left branch projects to N columns with bias
and sigmoid. The right branch projects to M columns with bias and square.
Fork exports both tensors with M = 64. Join uses M = N and adds the two
softmax outputs. The baseline uses the existing automatic CUDA shape
rule without region prices. Both policies run the same build and inputs
with independent caches and a 128 MiB budget.

Calibrate left then right, keeping the other branch fixed. Alternate
the order of separate and fused calls. After four warmup pairs, require
a gain above 5% in at least 15 of 20 [pairs](history/regions/pairs.csv.gz)
to change the incumbent. Each pair includes full host-to-host calls,
so the shared input and output transfers enter each time once.
Calibration is offline. Measure both policies in alternating order
after four warmups and compare [21-call medians](history/regions/regions.csv.gz).
Check every output against CPU within 1e-5 times max(1, absolute reference).

A separate Nsight Systems run primes both caches and replays each policy
once. The [activity summary](history/regions/kernels.csv) preserves kernel
order and transfer bytes. The extractor verifies exactly one varying
input upload, the expected weight uploads during priming, and one or two
result downloads per call. The shared intermediate stays on the device.
No device-to-device copy events were observed.

Run `python3 -B benchmarks/performance/regions.py` to check the saved
report. To collect a fresh comparison on a CUDA host use the commands below.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
bin=target/release/examples/budget
out=$(mktemp -d)
taskset -c 2 "$bin" --regions > "$out/regions.csv" 2> "$out/pairs.csv"
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/kernels" \
    taskset -c 2 "$bin" --regions-trace "$out/regions.csv" > "$out/trace.log" 2>&1
python3 -B benchmarks/performance/regions.py "$out"
```

F means fused and S means separate, in left then right order. The
baseline appears first. Transfer columns give upload and download bytes
common to both plans. Positive savings indicate lower latency.

| Graph | K×N / M | Rows | Plans | Median µs | Saved | Launches | H2D / D2H bytes | Peak bytes |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| fork | 64×64 / 64 | 1 | FF → FF | 24.420 / 23.833 | 2.40% | 3 / 3 | 256 / 512 | 34304 / 34304 |
| fork | 64×64 / 64 | 8 | FF → FF | 31.913 / 32.362 | -1.41% | 3 / 3 | 2048 / 4096 | 39680 / 39680 |
| fork | 64×64 / 64 | 64 | FF → FS | 46.730 / 43.543 | 6.82% | 3 / 4 | 16384 / 32768 | 82688 / 82688 |
| fork | 64×64 / 64 | 512 | FF → FF | 80.908 / 81.281 | -0.46% | 3 / 3 | 131072 / 262144 | 426752 / 426752 |
| fork | 64×64 / 64 | 4096 | FF → FF | 422.840 / 442.739 | -4.71% | 3 / 3 | 1048576 / 2097152 | 3179264 / 3179264 |
| fork | 128×512 / 64 | 1 | FF → FF | 31.257 / 31.301 | -0.14% | 3 / 3 | 512 / 2304 | 300544 / 300544 |
| fork | 128×512 / 64 | 8 | FF → FF | 34.078 / 34.639 | -1.65% | 3 / 3 | 4096 / 18432 | 320256 / 320256 |
| fork | 128×512 / 64 | 64 | SS → SS | 61.437 / 63.074 | -2.66% | 5 / 5 | 32768 / 147456 | 592640 / 592640 |
| fork | 128×512 / 64 | 512 | SS → FS | 251.497 / 237.306 | 5.64% | 5 / 4 | 262144 / 1179648 | 2657024 / 1739520 |
| fork | 128×512 / 64 | 4096 | SS → SS | 1204.213 / 1213.630 | -0.78% | 5 / 5 | 2097152 / 9437184 | 19172096 / 19172096 |
| fork | 512×128 / 64 | 1 | FF → FF | 31.585 / 31.665 | -0.25% | 3 / 3 | 2048 / 768 | 400128 / 400128 |
| fork | 512×128 / 64 | 8 | FF → FF | 33.802 / 33.160 | 1.90% | 3 / 3 | 16384 / 6144 | 428800 / 428800 |
| fork | 512×128 / 64 | 64 | SS → SS | 66.727 / 72.001 | -7.90% | 5 / 5 | 131072 / 49152 | 658176 / 658176 |
| fork | 512×128 / 64 | 512 | SS → SS | 200.557 / 201.206 | -0.32% | 5 / 5 | 1048576 / 393216 | 2493184 / 2493184 |
| fork | 512×128 / 64 | 4096 | SS → SS | 1065.009 / 1073.456 | -0.79% | 5 / 5 | 8388608 / 3145728 | 17173248 / 17173248 |
| fork | 127×255 / 64 | 1 | FF → FF | 31.305 / 31.579 | -0.88% | 3 / 3 | 508 / 1276 | 165620 / 165620 |
| fork | 127×255 / 64 | 8 | FF → FF | 33.127 / 33.367 | -0.72% | 3 / 3 | 4064 / 10208 | 178108 / 178108 |
| fork | 127×255 / 64 | 64 | SS → SS | 56.050 / 56.159 | -0.19% | 5 / 5 | 32512 / 81664 | 326908 / 326908 |
| fork | 127×255 / 64 | 512 | SS → SS | 157.863 / 158.649 | -0.50% | 5 / 5 | 260096 / 653312 | 1468412 / 1468412 |
| fork | 127×255 / 64 | 4096 | SS → SS | 793.250 / 782.385 | 1.37% | 5 / 5 | 2080768 / 5226496 | 10600444 / 10600444 |
| fork | 512×512 / 64 | 1 | FF → FF | 31.378 / 31.830 | -1.44% | 3 / 3 | 2048 / 2304 | 1188352 / 1188352 |
| fork | 512×512 / 64 | 8 | FF → FF | 35.195 / 35.295 | -0.28% | 3 / 3 | 16384 / 18432 | 1218816 / 1218816 |
| fork | 512×512 / 64 | 64 | SS → SS | 72.748 / 73.249 | -0.69% | 5 / 5 | 131072 / 147456 | 1577216 / 1577216 |
| fork | 512×512 / 64 | 512 | SS → SS | 317.864 / 320.316 | -0.77% | 5 / 5 | 1048576 / 1179648 | 4329728 / 4329728 |
| fork | 512×512 / 64 | 4096 | SS → SS | 1648.438 / 1657.437 | -0.55% | 5 / 5 | 8388608 / 9437184 | 26349824 / 26349824 |
| join | 64×64 / 64 | 1 | FF → FF | 25.095 / 25.537 | -1.76% | 6 / 6 | 256 / 256 | 34304 / 34304 |
| join | 64×64 / 64 | 8 | FF → FF | 25.568 / 25.636 | -0.27% | 6 / 6 | 2048 / 2048 | 39680 / 39680 |
| join | 64×64 / 64 | 64 | FF → FS | 45.222 / 41.308 | 8.66% | 6 / 7 | 16384 / 16384 | 82688 / 82688 |
| join | 64×64 / 64 | 512 | FF → FF | 64.773 / 65.146 | -0.58% | 6 / 6 | 131072 / 131072 | 426752 / 426752 |
| join | 64×64 / 64 | 4096 | FF → FF | 277.588 / 278.085 | -0.18% | 6 / 6 | 1048576 / 1048576 | 3179264 / 3179264 |
| join | 128×512 / 512 | 1 | FF → FF | 34.429 / 34.505 | -0.22% | 6 / 6 | 512 / 2048 | 535040 / 535040 |
| join | 128×512 / 512 | 8 | FF → FF | 37.286 / 37.536 | -0.67% | 6 / 6 | 4096 / 16384 | 578048 / 578048 |
| join | 128×512 / 512 | 64 | SS → SS | 61.132 / 67.468 | -10.36% | 8 / 8 | 32768 / 131072 | 922112 / 922112 |
| join | 128×512 / 512 | 512 | SS → SS | 261.575 / 263.980 | -0.92% | 8 / 8 | 262144 / 1048576 | 3674624 / 3674624 |
| join | 128×512 / 512 | 4096 | SS → FS | 1123.078 / 1030.754 | 8.22% | 8 / 7 | 2097152 / 8388608 | 25694720 / 25694720 |
| join | 512×128 / 128 | 1 | FF → FF | 33.591 / 34.032 | -1.31% | 6 / 6 | 2048 / 512 | 531456 / 531456 |
| join | 512×128 / 128 | 8 | FF → FF | 35.529 / 35.692 | -0.46% | 6 / 6 | 16384 / 4096 | 560128 / 560128 |
| join | 512×128 / 128 | 64 | SS → SS | 70.952 / 69.942 | 1.42% | 8 / 8 | 131072 / 32768 | 789504 / 789504 |
| join | 512×128 / 128 | 512 | SS → SS | 184.246 / 185.219 | -0.53% | 8 / 8 | 1048576 / 262144 | 2624512 / 2624512 |
| join | 512×128 / 128 | 4096 | SS → SS | 913.568 / 918.271 | -0.51% | 8 / 8 | 8388608 / 2097152 | 17304576 / 17304576 |
| join | 127×255 / 255 | 1 | FF → FF | 34.347 / 34.540 | -0.56% | 6 / 6 | 508 / 1020 | 264688 / 264688 |
| join | 127×255 / 255 | 8 | FF → FF | 35.902 / 35.925 | -0.06% | 6 / 6 | 4064 / 8160 | 286108 / 286108 |
| join | 127×255 / 255 | 64 | SS → SS | 52.949 / 54.094 | -2.16% | 8 / 8 | 32512 / 65280 | 457468 / 457468 |
| join | 127×255 / 255 | 512 | SS → SS | 166.072 / 165.965 | 0.06% | 8 / 8 | 260096 / 522240 | 1828348 / 1828348 |
| join | 127×255 / 255 | 4096 | SS → FS | 653.596 / 608.825 | 6.85% | 8 / 7 | 2080768 / 4177920 | 12795388 / 12795388 |
| join | 512×512 / 512 | 1 | FF → FF | 33.293 / 33.565 | -0.82% | 6 / 6 | 2048 / 2048 | 2109440 / 2109440 |
| join | 512×512 / 512 | 8 | FF → FF | 45.303 / 45.535 | -0.51% | 6 / 6 | 16384 / 16384 | 2152448 / 2152448 |
| join | 512×512 / 512 | 64 | SS → SS | 81.182 / 81.040 | 0.17% | 8 / 8 | 131072 / 131072 | 2496512 / 2496512 |
| join | 512×512 / 512 | 512 | SS → SS | 302.682 / 303.294 | -0.20% | 8 / 8 | 1048576 / 1048576 | 5249024 / 5249024 |
| join | 512×512 / 512 | 4096 | SS → SS | 1595.355 / 1597.901 | -0.16% | 8 / 8 | 8388608 / 8388608 | 27269120 / 27269120 |

## Automatic fusion discovery and plan reuse

On black (RTX 4070 Ti SUPER), 39 of 50 repeated host-to-host cases ran
faster than [the #112 region policy](#fusion-in-branched-graphs). Median
time saved across cases was 4.41%. All cases reproduced the saved choices,
kernel names and order, transfer bytes and logical device peak. The runtime
now discovers roots through the installed backend. Preparing the session
once moves graph matching, fusion selection and liveness analysis outside
the repeated call. A runtime test counts backend selections and checks
that changing inputs and weight keys triggers no further selections.

| Graph | Faster | Median saved | Launches | H2D bytes | D2H bytes | Largest device peak in bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fork | 22/25 | 4.43% | 99 | 25,146,332 | 33,534,684 | 26,349,824 |
| Join | 17/25 | 4.40% | 173 | 25,146,332 | 27,543,004 | 27,269,120 |
| Both | 39/50 | 4.41% | 272 | 50,292,664 | 61,077,688 | 27,269,120 |

Discovery took a median 4.44 µs per case and preparation 4.00 µs.
These are one-time measurements with the graph resolved and the backend
installed. They exclude loading calibration data and registering prices.
The steady-state savings apply to repeated calls. Include setup costs
when assessing a single call.

The largest regression was the eight-row 64×64 join. Its median rose
from 25.636 to 32.228 µs (25.71%). The new samples cluster around 24–25
and 32–33 µs with the same six launches and 2,048 bytes in each direction.
The historical comparison cannot isolate the source of that variation.

### Measurement and reproduction

The example finds both live projection roots automatically. The benchmark
uses their graph order to load the [saved #112 trials](history/regions/pairs.csv.gz)
for the same fixtures. The comparison uses policy 1 in the
[saved timings](history/regions/regions.csv.gz) and
[activity summary](history/regions/kernels.csv). Neither old policy was
rerun. The earlier sweep alternated two policies and the new one runs
only the prepared policy. Both include input validation, transfers,
execution and synchronization under the same 128 MiB budget.

For each of the [first](history/auto-regions/regions.csv.gz),
[second](history/auto-regions/regions2.csv.gz) and
[third](history/auto-regions/regions3.csv.gz) sweeps, discard four calls
and take the median of 21. Report the median of those three medians.
Check every output against CPU at 1e-5 times max(1, absolute reference).
The baseline has one 21-call sample per case. A separate Nsight Systems
[trace summary](history/auto-regions/kernels.csv) covers one warm call
per case. Counts and transfers are summed across shapes. Peak bytes
exclude driver and allocator pools.

Run `python3 -B benchmarks/performance/auto_regions.py` for the archived
comparison. To reproduce on black, run the following commands.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
bin=target/release/examples/budget
out=$(mktemp -d)
gzip -dc benchmarks/performance/history/regions/pairs.csv.gz > "$out/pairs.csv"
for i in "" 2 3; do
    taskset -c 2 "$bin" --auto-regions "$out/pairs.csv" > "$out/regions$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/kernels" \
    taskset -c 2 "$bin" --auto-regions-trace "$out/pairs.csv" > "$out/trace.log" 2>&1
python3 -B benchmarks/performance/auto_regions.py "$out"
```

The time column gives #112 followed by prepared execution. Positive
savings indicate lower latency. Counts, bytes and peaks apply to both.

| Graph | K×N / M | Rows | Discover / prepare µs | Median µs | Saved | Launches | H2D / D2H bytes | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 64×64 / 64 | 1 | 10.422 / 3.865 | 23.833 / 29.655 | -24.43% | 3 | 256 / 512 | 34304 |
| fork | 64×64 / 64 | 8 | 3.061 / 2.608 | 32.362 / 30.320 | 6.31% | 3 | 2048 / 4096 | 39680 |
| fork | 64×64 / 64 | 64 | 2.240 / 4.038 | 43.543 / 42.156 | 3.19% | 4 | 16384 / 32768 | 82688 |
| fork | 64×64 / 64 | 512 | 7.454 / 4.458 | 81.281 / 78.756 | 3.11% | 3 | 131072 / 262144 | 426752 |
| fork | 64×64 / 64 | 4096 | 3.372 / 4.933 | 442.739 / 395.110 | 10.76% | 3 | 1048576 / 2097152 | 3179264 |
| fork | 128×512 / 64 | 1 | 3.391 / 3.059 | 31.301 / 30.122 | 3.77% | 3 | 512 / 2304 | 300544 |
| fork | 128×512 / 64 | 8 | 2.239 / 2.080 | 34.639 / 33.380 | 3.63% | 3 | 4096 / 18432 | 320256 |
| fork | 128×512 / 64 | 64 | 4.713 / 3.424 | 63.074 / 56.507 | 10.41% | 5 | 32768 / 147456 | 592640 |
| fork | 128×512 / 64 | 512 | 4.185 / 3.950 | 237.306 / 225.015 | 5.18% | 4 | 262144 / 1179648 | 1739520 |
| fork | 128×512 / 64 | 4096 | 4.865 / 10.795 | 1213.630 / 1159.875 | 4.43% | 5 | 2097152 / 9437184 | 19172096 |
| fork | 512×128 / 64 | 1 | 6.325 / 4.712 | 31.665 / 29.565 | 6.63% | 3 | 2048 / 768 | 400128 |
| fork | 512×128 / 64 | 8 | 2.316 / 2.323 | 33.160 / 31.776 | 4.17% | 3 | 16384 / 6144 | 428800 |
| fork | 512×128 / 64 | 64 | 4.468 / 3.274 | 72.001 / 64.369 | 10.60% | 5 | 131072 / 49152 | 658176 |
| fork | 512×128 / 64 | 512 | 5.099 / 4.685 | 201.206 / 192.248 | 4.45% | 5 | 1048576 / 393216 | 2493184 |
| fork | 512×128 / 64 | 4096 | 4.957 / 9.463 | 1073.456 / 973.629 | 9.30% | 5 | 8388608 / 3145728 | 17173248 |
| fork | 127×255 / 64 | 1 | 5.892 / 4.586 | 31.579 / 30.173 | 4.45% | 3 | 508 / 1276 | 165620 |
| fork | 127×255 / 64 | 8 | 2.483 / 2.225 | 33.367 / 31.303 | 6.19% | 3 | 4064 / 10208 | 178108 |
| fork | 127×255 / 64 | 64 | 4.508 / 3.596 | 56.159 / 53.582 | 4.59% | 5 | 32512 / 81664 | 326908 |
| fork | 127×255 / 64 | 512 | 3.461 / 4.048 | 158.649 / 151.969 | 4.21% | 5 | 260096 / 653312 | 1468412 |
| fork | 127×255 / 64 | 4096 | 5.441 / 5.924 | 782.385 / 750.784 | 4.04% | 5 | 2080768 / 5226496 | 10600444 |
| fork | 512×512 / 64 | 1 | 5.093 / 3.950 | 31.830 / 30.016 | 5.70% | 3 | 2048 / 2304 | 1188352 |
| fork | 512×512 / 64 | 8 | 2.535 / 2.058 | 35.295 / 33.833 | 4.14% | 3 | 16384 / 18432 | 1218816 |
| fork | 512×512 / 64 | 64 | 4.641 / 3.873 | 73.249 / 79.745 | -8.87% | 5 | 131072 / 147456 | 1577216 |
| fork | 512×512 / 64 | 512 | 3.652 / 4.158 | 320.316 / 307.536 | 3.99% | 5 | 1048576 / 1179648 | 4329728 |
| fork | 512×512 / 64 | 4096 | 5.194 / 11.786 | 1657.437 / 1675.229 | -1.07% | 5 | 8388608 / 9437184 | 26349824 |
| join | 64×64 / 64 | 1 | 6.942 / 5.185 | 25.537 / 24.329 | 4.73% | 6 | 256 / 256 | 34304 |
| join | 64×64 / 64 | 8 | 3.166 / 2.486 | 25.636 / 32.228 | -25.71% | 6 | 2048 / 2048 | 39680 |
| join | 64×64 / 64 | 64 | 2.347 / 4.178 | 41.308 / 48.189 | -16.66% | 7 | 16384 / 16384 | 82688 |
| join | 64×64 / 64 | 512 | 2.618 / 2.497 | 65.146 / 64.043 | 1.69% | 6 | 131072 / 131072 | 426752 |
| join | 64×64 / 64 | 4096 | 2.897 / 3.971 | 278.085 / 268.423 | 3.47% | 6 | 1048576 / 1048576 | 3179264 |
| join | 128×512 / 512 | 1 | 3.218 / 3.235 | 34.505 / 32.971 | 4.45% | 6 | 512 / 2048 | 535040 |
| join | 128×512 / 512 | 8 | 2.501 / 2.290 | 37.536 / 35.389 | 5.72% | 6 | 4096 / 16384 | 578048 |
| join | 128×512 / 512 | 64 | 4.419 / 3.637 | 67.468 / 67.877 | -0.61% | 8 | 32768 / 131072 | 922112 |
| join | 128×512 / 512 | 512 | 4.149 / 4.775 | 263.980 / 231.068 | 12.47% | 8 | 262144 / 1048576 | 3674624 |
| join | 128×512 / 512 | 4096 | 5.036 / 12.739 | 1030.754 / 985.425 | 4.40% | 7 | 2097152 / 8388608 | 25694720 |
| join | 512×128 / 128 | 1 | 5.994 / 4.492 | 34.032 / 31.944 | 6.14% | 6 | 2048 / 512 | 531456 |
| join | 512×128 / 128 | 8 | 2.792 / 2.404 | 35.692 / 33.711 | 5.55% | 6 | 16384 / 4096 | 560128 |
| join | 512×128 / 128 | 64 | 4.805 / 3.635 | 69.942 / 70.407 | -0.66% | 8 | 131072 / 32768 | 789504 |
| join | 512×128 / 128 | 512 | 6.186 / 4.953 | 185.219 / 175.074 | 5.48% | 8 | 1048576 / 262144 | 2624512 |
| join | 512×128 / 128 | 4096 | 5.542 / 8.548 | 918.271 / 847.863 | 7.67% | 8 | 8388608 / 2097152 | 17304576 |
| join | 127×255 / 255 | 1 | 5.377 / 4.152 | 34.540 / 32.697 | 5.34% | 6 | 508 / 1020 | 264688 |
| join | 127×255 / 255 | 8 | 2.633 / 2.565 | 35.925 / 34.198 | 4.81% | 6 | 4064 / 8160 | 286108 |
| join | 127×255 / 255 | 64 | 4.210 / 2.980 | 54.094 / 51.695 | 4.43% | 8 | 32512 / 65280 | 457468 |
| join | 127×255 / 255 | 512 | 3.574 / 3.848 | 165.965 / 151.149 | 8.93% | 8 | 260096 / 522240 | 1828348 |
| join | 127×255 / 255 | 4096 | 4.576 / 6.672 | 608.825 / 615.044 | -1.02% | 7 | 2080768 / 4177920 | 12795388 |
| join | 512×512 / 512 | 1 | 5.236 / 4.230 | 33.565 / 32.204 | 4.05% | 6 | 2048 / 2048 | 2109440 |
| join | 512×512 / 512 | 8 | 3.173 / 2.894 | 45.535 / 43.858 | 3.68% | 6 | 16384 / 16384 | 2152448 |
| join | 512×512 / 512 | 64 | 5.621 / 4.146 | 81.040 / 81.692 | -0.80% | 8 | 131072 / 131072 | 2496512 |
| join | 512×512 / 512 | 512 | 4.326 / 4.337 | 303.294 / 308.262 | -1.64% | 8 | 1048576 / 1048576 | 5249024 |
| join | 512×512 / 512 | 4096 | 5.470 / 13.550 | 1597.901 / 1643.699 | -2.87% | 8 | 8388608 / 8388608 | 27269120 |

## Short graph transfers

The eight-row 64×64 join took 24.152 µs on black, down 25.06% from
#113 and 5.79% from #112. Its six kernels, 2,048 bytes each way and
39,680 logical device bytes stayed constant. Across 50 cases, 37 improved
over #113 (median saving 1.07%) and 41 over #112 (6.13%). The largest
slowdown against #113 was 6.21% for the 512-row 127×255 join. The
64-row 64×64 join still took 16.99% longer than #112 and 0.28% longer
than #113. Both cases exceed the short transfer threshold. Historical
comparisons include machine variation and the different #112 run order.

### Where the time went

The isolated probe ran the same join 1,024 times on CPU core 2 of
black (i7-14700KF, RTX 4070 Ti SUPER). Discard the first 24 calls.
Nsight Systems 2025.5.2 changed host timing substantially. Each row in
the [before](history/short-graph/before_profile.csv.gz) and
[after](history/short-graph/after_profile.csv.gz) files combines the
same trial index from two independent runs. Only elapsed_ns comes from
the untraced run. Values below are medians in µs except the counts.

| Version | Wall | Calls ≥28 µs | Traced wall | H2D | End of H2D to first kernel | Six kernels summed | D2H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #113 with probe | 32.250 | 960/1000 | 39.281 | 0.352 | 5.184 | 7.552 | 0.800 |
| #114 | 24.004 | 0/1000 | 35.883 | 0.352 | 1.248 | 7.552 | 0.800 |

To isolate the two latency clusters without tracing, the
[controls](history/short-graph/controls.csv.gz) timed allocation plus
upload submission, upload wait, optional producer wait, output copy API
and final wait separately with host timers. All used blocking uploads
and omitted the redundant second read fence. For ordinary pageable
output (mode 0), grouping at the 28 µs valley yielded 259 fast and 741
slow calls. Median upload wait was 3.033 µs in both groups. The output
copy API took 4.878 vs 13.092 µs, accounting for the gap between
24.416 and 32.357 µs. Waiting for producers before issuing the read
(mode 1) brought the overall median to 27.057 µs. Pinning only the
output (mode 2) shifted the wait to the final fence (11.450 µs,
31.494 µs total). This localizes the extra wait to requesting the read
behind outstanding work. Driver internals and the reason the historical
runs sampled different proportions of slow calls remain unknown.

CUDA now waits before small reads and uses the read's own completion
fence. Queueing small varying inputs on the compute stream removes the
blocking upload wait. The 4 KiB cutoff bounds additional pinned host
storage to one reusable buffer per device. Cold allocation falls outside
the warm timings. Larger transfers retain blocking host semantics.

### Replay and comparison

Run `python3 -B benchmarks/performance/short_graph.py` for the saved
comparison. The [first](history/short-graph/regions.csv.gz),
[second](history/short-graph/regions2.csv.gz) and
[third](history/short-graph/regions3.csv.gz) sweeps and the
[activity summary](history/short-graph/kernels.csv)
use the [#113 protocol](#automatic-fusion-discovery-and-plan-reuse)
and saved #112 calibration. The report verifies fusion choices, kernel
order, transfer sizes and logical device peak against both archives.
For one warm call per case the totals stayed at 272 launches,
50,292,664 bytes H2D and 61,077,688 bytes D2H. The largest logical peak
was 27,269,120 bytes, excluding driver pools and host staging.

To collect new data, run the #113 commands above on the new code.
Set BEFORE to a release budget executable built from #113 with only
the example changes in this PR. Keep the same output directory.

```bash
for name in before after; do
    exe="$bin"
    if [ "$name" = before ]; then exe="$BEFORE"; fi
    taskset -c 2 "$exe" --auto-regions "$out/pairs.csv" --probe-join > "$out/$name.csv"
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/$name" \
        taskset -c 2 "$exe" --auto-regions "$out/pairs.csv" --probe-join > "$out/$name.log" 2>&1
done
python3 -B benchmarks/performance/short_graph.py "$out"
```

Positive savings mean lower elapsed time. Resource columns apply to
all three versions.

| Graph | K×N / M | Rows | µs #112 / #113 / #114 | Saved vs #112 / #113 | Launches | H2D / D2H bytes | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 64×64 / 64 | 1 | 23.833 / 29.655 / 21.367 | 10.35% / 27.95% | 3 | 256 / 512 | 34304 |
| fork | 64×64 / 64 | 8 | 32.362 / 30.320 / 22.164 | 31.51% / 26.90% | 3 | 2048 / 4096 | 39680 |
| fork | 64×64 / 64 | 64 | 43.543 / 42.156 / 42.049 | 3.43% / 0.25% | 4 | 16384 / 32768 | 82688 |
| fork | 64×64 / 64 | 512 | 81.281 / 78.756 / 78.341 | 3.62% / 0.53% | 3 | 131072 / 262144 | 426752 |
| fork | 64×64 / 64 | 4096 | 442.739 / 395.110 / 394.414 | 10.92% / 0.18% | 3 | 1048576 / 2097152 | 3179264 |
| fork | 128×512 / 64 | 1 | 31.301 / 30.122 / 22.468 | 28.22% / 25.41% | 3 | 512 / 2304 | 300544 |
| fork | 128×512 / 64 | 8 | 34.639 / 33.380 / 30.283 | 12.58% / 9.28% | 3 | 4096 / 18432 | 320256 |
| fork | 128×512 / 64 | 64 | 63.074 / 56.507 / 55.735 | 11.64% / 1.37% | 5 | 32768 / 147456 | 592640 |
| fork | 128×512 / 64 | 512 | 237.306 / 225.015 / 223.420 | 5.85% / 0.71% | 4 | 262144 / 1179648 | 1739520 |
| fork | 128×512 / 64 | 4096 | 1213.630 / 1159.875 / 1135.789 | 6.41% / 2.08% | 5 | 2097152 / 9437184 | 19172096 |
| fork | 512×128 / 64 | 1 | 31.665 / 29.565 / 23.892 | 24.55% / 19.19% | 3 | 2048 / 768 | 400128 |
| fork | 512×128 / 64 | 8 | 33.160 / 31.776 / 29.035 | 12.44% / 8.63% | 3 | 16384 / 6144 | 428800 |
| fork | 512×128 / 64 | 64 | 72.001 / 64.369 / 63.364 | 12.00% / 1.56% | 5 | 131072 / 49152 | 658176 |
| fork | 512×128 / 64 | 512 | 201.206 / 192.248 / 189.791 | 5.67% / 1.28% | 5 | 1048576 / 393216 | 2493184 |
| fork | 512×128 / 64 | 4096 | 1073.456 / 973.629 / 978.517 | 8.84% / -0.50% | 5 | 8388608 / 3145728 | 17173248 |
| fork | 127×255 / 64 | 1 | 31.579 / 30.173 / 22.916 | 27.43% / 24.05% | 3 | 508 / 1276 | 165620 |
| fork | 127×255 / 64 | 8 | 33.367 / 31.303 / 28.339 | 15.07% / 9.47% | 3 | 4064 / 10208 | 178108 |
| fork | 127×255 / 64 | 64 | 56.159 / 53.582 / 53.742 | 4.30% / -0.30% | 5 | 32512 / 81664 | 326908 |
| fork | 127×255 / 64 | 512 | 158.649 / 151.969 / 152.232 | 4.04% / -0.17% | 5 | 260096 / 653312 | 1468412 |
| fork | 127×255 / 64 | 4096 | 782.385 / 750.784 / 761.018 | 2.73% / -1.36% | 5 | 2080768 / 5226496 | 10600444 |
| fork | 512×512 / 64 | 1 | 31.830 / 30.016 / 23.974 | 24.68% / 20.13% | 3 | 2048 / 2304 | 1188352 |
| fork | 512×512 / 64 | 8 | 35.295 / 33.833 / 33.606 | 4.79% / 0.67% | 3 | 16384 / 18432 | 1218816 |
| fork | 512×512 / 64 | 64 | 73.249 / 79.745 / 79.271 | -8.22% / 0.59% | 5 | 131072 / 147456 | 1577216 |
| fork | 512×512 / 64 | 512 | 320.316 / 307.536 / 306.478 | 4.32% / 0.34% | 5 | 1048576 / 1179648 | 4329728 |
| fork | 512×512 / 64 | 4096 | 1657.437 / 1675.229 / 1675.684 | -1.10% / -0.03% | 5 | 8388608 / 9437184 | 26349824 |
| join | 64×64 / 64 | 1 | 25.537 / 24.329 / 23.608 | 7.55% / 2.96% | 6 | 256 / 256 | 34304 |
| join | 64×64 / 64 | 8 | 25.636 / 32.228 / 24.152 | 5.79% / 25.06% | 6 | 2048 / 2048 | 39680 |
| join | 64×64 / 64 | 64 | 41.308 / 48.189 / 48.326 | -16.99% / -0.28% | 7 | 16384 / 16384 | 82688 |
| join | 64×64 / 64 | 512 | 65.146 / 64.043 / 66.307 | -1.78% / -3.54% | 6 | 131072 / 131072 | 426752 |
| join | 64×64 / 64 | 4096 | 278.085 / 268.423 / 271.739 | 2.28% / -1.24% | 6 | 1048576 / 1048576 | 3179264 |
| join | 128×512 / 512 | 1 | 34.505 / 32.971 / 27.944 | 19.01% / 15.25% | 6 | 512 / 2048 | 535040 |
| join | 128×512 / 512 | 8 | 37.536 / 35.389 / 32.360 | 13.79% / 8.56% | 6 | 4096 / 16384 | 578048 |
| join | 128×512 / 512 | 64 | 67.468 / 67.877 / 67.631 | -0.24% / 0.36% | 8 | 32768 / 131072 | 922112 |
| join | 128×512 / 512 | 512 | 263.980 / 231.068 / 229.098 | 13.21% / 0.85% | 8 | 262144 / 1048576 | 3674624 |
| join | 128×512 / 512 | 4096 | 1030.754 / 985.425 / 971.257 | 5.77% / 1.44% | 7 | 2097152 / 8388608 | 25694720 |
| join | 512×128 / 128 | 1 | 34.032 / 31.944 / 26.513 | 22.09% / 17.00% | 6 | 2048 / 512 | 531456 |
| join | 512×128 / 128 | 8 | 35.692 / 33.711 / 31.794 | 10.92% / 5.69% | 6 | 16384 / 4096 | 560128 |
| join | 512×128 / 128 | 64 | 69.942 / 70.407 / 70.001 | -0.08% / 0.58% | 8 | 131072 / 32768 | 789504 |
| join | 512×128 / 128 | 512 | 185.219 / 175.074 / 172.442 | 6.90% / 1.50% | 8 | 1048576 / 262144 | 2624512 |
| join | 512×128 / 128 | 4096 | 918.271 / 847.863 / 847.701 | 7.69% / 0.02% | 8 | 8388608 / 2097152 | 17304576 |
| join | 127×255 / 255 | 1 | 34.540 / 32.697 / 26.966 | 21.93% / 17.53% | 6 | 508 / 1020 | 264688 |
| join | 127×255 / 255 | 8 | 35.925 / 34.198 / 30.691 | 14.57% / 10.25% | 6 | 4064 / 8160 | 286108 |
| join | 127×255 / 255 | 64 | 54.094 / 51.695 / 53.217 | 1.62% / -2.94% | 8 | 32512 / 65280 | 457468 |
| join | 127×255 / 255 | 512 | 165.965 / 151.149 / 160.528 | 3.28% / -6.21% | 8 | 260096 / 522240 | 1828348 |
| join | 127×255 / 255 | 4096 | 608.825 / 615.044 / 633.490 | -4.05% / -3.00% | 7 | 2080768 / 4177920 | 12795388 |
| join | 512×512 / 512 | 1 | 33.565 / 32.204 / 29.418 | 12.36% / 8.65% | 6 | 2048 / 2048 | 2109440 |
| join | 512×512 / 512 | 8 | 45.535 / 43.858 / 43.894 | 3.60% / -0.08% | 6 | 16384 / 16384 | 2152448 |
| join | 512×512 / 512 | 64 | 81.040 / 81.692 / 79.413 | 2.01% / 2.79% | 8 | 131072 / 131072 | 2496512 |
| join | 512×512 / 512 | 512 | 303.294 / 308.262 / 306.687 | -1.12% / 0.51% | 8 | 1048576 / 1048576 | 5249024 |
| join | 512×512 / 512 | 4096 | 1597.901 / 1643.699 / 1646.705 | -3.05% / -0.18% | 8 | 8388608 / 8388608 | 27269120 |

## Sixteen KiB graph transfers

The 64-row 64×64 join took 40.142 µs on black, saving 16.93% against
#114 (48.326 µs) and 2.82% against #112 (41.308 µs). Both transfers
are 16 KiB, outside #114's 4 KiB limit. CUDA now queues varying inputs
and waits for producers before output reads up to 16 KiB per transfer.
One reusable pinned host buffer grows from 4 to 16 KiB per Device.
This limit covers the observed case and bounds host memory. The test
includes sizes immediately below and above the boundary.

### Why the median changed

The [#114 probe](history/medium-graph/before_profile.csv.gz) reproduced
two clusters. Nsight Systems on black (RTX 4070 Ti SUPER) showed where
the extra time accumulated. Split the 1,000 traced calls at 52 µs,
between the two clusters. All timings are medians in µs.

| Traced #114 calls | Count | Wall | Seven kernels summed | Last kernel end to D2H start | D2H API | GPU copy D2H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Below 52 µs | 854 | 47.648 | 18.208 | 0.928 | 8.377 | 1.280 |
| At least 52 µs | 146 | 55.636 | 18.176 | 8.848 | 16.458 | 1.280 |

The extra 7.920 µs before the GPU started the read accounts for nearly
all the difference. That interval overlaps the host copy API. Issuing
a pageable read with work outstanding exposed this delay. The
[controls](history/medium-graph/controls.csv.gz) tested each change
separately in a single build with independent switches.

| Mode | Queue input | Wait before read | Untraced median µs | Calls ≥45 µs out of 1,000 |
| --- | --- | --- | ---: | ---: |
| 0 | No | No | 47.384 | 949 |
| 1 | No | Yes | 42.389 | 5 |
| 2 | Yes | No | 43.682 | 42 |
| 3 | Yes | Yes | 38.723 | 25 |

In the [production build](history/medium-graph/after_profile.csv.gz),
the traced median gap from upload completion to first kernel fell from
5.280 to 0.640 µs. The median gap before the read rose from 0.960 to
4.064 µs with the explicit wait. Median kernel time stayed at 18.208 µs.
In separate untraced probes, 437/1,000 calls took at least 45 µs before
and 1/1,000 after. Medians were 41.153 and 38.869 µs. The frequency
of slow calls varies enough to move the median between clusters.
The historical sweeps cannot reveal why that frequency changed or
which driver mechanism delayed the read.

### Comparison and replay

Use the [#113 protocol](#automatic-fusion-discovery-and-plan-reuse)
with three sweeps ([first](history/medium-graph/regions.csv.gz),
[second](history/medium-graph/regions2.csv.gz),
[third](history/medium-graph/regions3.csv.gz)) and one
[warm trace](history/medium-graph/kernels.csv) per shape. Reuse the
#112 and #114 archives. The newly eligible range (over 4 through
16 KiB for any single input or output) covers 14 cases. Eleven improved
over #114 with a median saving across the 14 of 8.74%. Across all
50 cases, 30 improved over #114 (median 0.11%) and 44 over #112
(median 7.87%). The worst change against #114 was an 8.45% slowdown
for the 512-row 128×512 fork, outside the changed range. The worst
within range was 5.47% for the same fork at 64 rows.

Every case retained its choices, kernel sequence, traffic and logical
device peak. One warm call per case totaled 272 launches, 50,292,664
bytes H2D and 61,077,688 bytes D2H. The maximum logical peak was
27,269,120 bytes. The table uses common resource columns for all versions.

Run `python3 -B benchmarks/performance/medium_graph.py` for offline replay.
For fresh traces follow the [short graph commands](#replay-and-comparison)
with #114 plus the new example flag as BEFORE, replacing `--probe-join`
with `--probe-join-64`. Each probe drops 24 of 1,024 calls.
The elapsed_ns column comes from a separate run without Nsight.
For mode0.csv through mode3.csv repeat the untraced probe with the
two switches in the table. In a temporary benchmark build, force
`enqueue_input` to call `upload` when bit 1 is clear and skip the
pre-read `finish_graph_step` when bit 0 is clear. Keep the final read
fence in every mode. Run `python3 -B benchmarks/performance/medium_graph.py "$out"`
to extract the profiles and compare the sweeps.

| Graph | K×N / M | Rows | µs #112 / #114 / #115 | Saved vs #112 / #114 | Launches | H2D / D2H bytes | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 64×64 / 64 | 1 | 23.833 / 21.367 / 21.468 | 9.92% / -0.47% | 3 | 256 / 512 | 34304 |
| fork | 64×64 / 64 | 8 | 32.362 / 22.164 / 22.248 | 31.25% / -0.38% | 3 | 2048 / 4096 | 39680 |
| fork | 64×64 / 64 | 64 | 43.543 / 42.049 / 40.081 | 7.95% / 4.68% | 4 | 16384 / 32768 | 82688 |
| fork | 64×64 / 64 | 512 | 81.281 / 78.341 / 78.729 | 3.14% / -0.50% | 3 | 131072 / 262144 | 426752 |
| fork | 64×64 / 64 | 4096 | 442.739 / 394.414 / 406.726 | 8.13% / -3.12% | 3 | 1048576 / 2097152 | 3179264 |
| fork | 128×512 / 64 | 1 | 31.301 / 22.468 / 22.653 | 27.63% / -0.82% | 3 | 512 / 2304 | 300544 |
| fork | 128×512 / 64 | 8 | 34.639 / 30.283 / 26.043 | 24.82% / 14.00% | 3 | 4096 / 18432 | 320256 |
| fork | 128×512 / 64 | 64 | 63.074 / 55.735 / 58.782 | 6.80% / -5.47% | 5 | 32768 / 147456 | 592640 |
| fork | 128×512 / 64 | 512 | 237.306 / 223.420 / 242.295 | -2.10% / -8.45% | 4 | 262144 / 1179648 | 1739520 |
| fork | 128×512 / 64 | 4096 | 1213.630 / 1135.789 / 1153.390 | 4.96% / -1.55% | 5 | 2097152 / 9437184 | 19172096 |
| fork | 512×128 / 64 | 1 | 31.665 / 23.892 / 23.800 | 24.84% / 0.39% | 3 | 2048 / 768 | 400128 |
| fork | 512×128 / 64 | 8 | 33.160 / 29.035 / 25.705 | 22.48% / 11.47% | 3 | 16384 / 6144 | 428800 |
| fork | 512×128 / 64 | 64 | 72.001 / 63.364 / 63.576 | 11.70% / -0.33% | 5 | 131072 / 49152 | 658176 |
| fork | 512×128 / 64 | 512 | 201.206 / 189.791 / 192.964 | 4.10% / -1.67% | 5 | 1048576 / 393216 | 2493184 |
| fork | 512×128 / 64 | 4096 | 1073.456 / 978.517 / 985.170 | 8.22% / -0.68% | 5 | 8388608 / 3145728 | 17173248 |
| fork | 127×255 / 64 | 1 | 31.579 / 22.916 / 22.913 | 27.44% / 0.01% | 3 | 508 / 1276 | 165620 |
| fork | 127×255 / 64 | 8 | 33.367 / 28.339 / 24.690 | 26.00% / 12.88% | 3 | 4064 / 10208 | 178108 |
| fork | 127×255 / 64 | 64 | 56.159 / 53.742 / 53.917 | 3.99% / -0.33% | 5 | 32512 / 81664 | 326908 |
| fork | 127×255 / 64 | 512 | 158.649 / 152.232 / 142.232 | 10.35% / 6.57% | 5 | 260096 / 653312 | 1468412 |
| fork | 127×255 / 64 | 4096 | 782.385 / 761.018 / 764.452 | 2.29% / -0.45% | 5 | 2080768 / 5226496 | 10600444 |
| fork | 512×512 / 64 | 1 | 31.830 / 23.974 / 24.094 | 24.30% / -0.50% | 3 | 2048 / 2304 | 1188352 |
| fork | 512×512 / 64 | 8 | 35.295 / 33.606 / 29.430 | 16.62% / 12.43% | 3 | 16384 / 18432 | 1218816 |
| fork | 512×512 / 64 | 64 | 73.249 / 79.271 / 79.222 | -8.15% / 0.06% | 5 | 131072 / 147456 | 1577216 |
| fork | 512×512 / 64 | 512 | 320.316 / 306.478 / 306.770 | 4.23% / -0.10% | 5 | 1048576 / 1179648 | 4329728 |
| fork | 512×512 / 64 | 4096 | 1657.437 / 1675.684 / 1688.132 | -1.85% / -0.74% | 5 | 8388608 / 9437184 | 26349824 |
| join | 64×64 / 64 | 1 | 25.537 / 23.608 / 23.599 | 7.59% / 0.04% | 6 | 256 / 256 | 34304 |
| join | 64×64 / 64 | 8 | 25.636 / 24.152 / 24.109 | 5.96% / 0.18% | 6 | 2048 / 2048 | 39680 |
| join | 64×64 / 64 | 64 | 41.308 / 48.326 / 40.142 | 2.82% / 16.93% | 7 | 16384 / 16384 | 82688 |
| join | 64×64 / 64 | 512 | 65.146 / 66.307 / 63.845 | 2.00% / 3.71% | 6 | 131072 / 131072 | 426752 |
| join | 64×64 / 64 | 4096 | 278.085 / 271.739 / 269.871 | 2.95% / 0.69% | 6 | 1048576 / 1048576 | 3179264 |
| join | 128×512 / 512 | 1 | 34.505 / 27.944 / 27.884 | 19.19% / 0.21% | 6 | 512 / 2048 | 535040 |
| join | 128×512 / 512 | 8 | 37.536 / 32.360 / 31.947 | 14.89% / 1.28% | 6 | 4096 / 16384 | 578048 |
| join | 128×512 / 512 | 64 | 67.468 / 67.631 / 65.952 | 2.25% / 2.48% | 8 | 32768 / 131072 | 922112 |
| join | 128×512 / 512 | 512 | 263.980 / 229.098 / 230.839 | 12.55% / -0.76% | 8 | 262144 / 1048576 | 3674624 |
| join | 128×512 / 512 | 4096 | 1030.754 / 971.257 / 971.250 | 5.77% / 0.00% | 7 | 2097152 / 8388608 | 25694720 |
| join | 512×128 / 128 | 1 | 34.032 / 26.513 / 26.474 | 22.21% / 0.15% | 6 | 2048 / 512 | 531456 |
| join | 512×128 / 128 | 8 | 35.692 / 31.794 / 28.181 | 21.04% / 11.36% | 6 | 16384 / 4096 | 560128 |
| join | 512×128 / 128 | 64 | 69.942 / 70.001 / 64.661 | 7.55% / 7.63% | 8 | 131072 / 32768 | 789504 |
| join | 512×128 / 128 | 512 | 185.219 / 172.442 / 178.784 | 3.47% / -3.68% | 8 | 1048576 / 262144 | 2624512 |
| join | 512×128 / 128 | 4096 | 918.271 / 847.701 / 846.689 | 7.80% / 0.12% | 8 | 8388608 / 2097152 | 17304576 |
| join | 127×255 / 255 | 1 | 34.540 / 26.966 / 26.850 | 22.26% / 0.43% | 6 | 508 / 1020 | 264688 |
| join | 127×255 / 255 | 8 | 35.925 / 30.691 / 28.815 | 19.79% / 6.11% | 6 | 4064 / 8160 | 286108 |
| join | 127×255 / 255 | 64 | 54.094 / 53.217 / 51.384 | 5.01% / 3.44% | 8 | 32512 / 65280 | 457468 |
| join | 127×255 / 255 | 512 | 165.965 / 160.528 / 152.756 | 7.96% / 4.84% | 8 | 260096 / 522240 | 1828348 |
| join | 127×255 / 255 | 4096 | 608.825 / 633.490 / 628.975 | -3.31% / 0.71% | 7 | 2080768 / 4177920 | 12795388 |
| join | 512×512 / 512 | 1 | 33.565 / 29.418 / 29.391 | 12.44% / 0.09% | 6 | 2048 / 2048 | 2109440 |
| join | 512×512 / 512 | 8 | 45.535 / 43.894 / 36.889 | 18.99% / 15.96% | 6 | 16384 / 16384 | 2152448 |
| join | 512×512 / 512 | 64 | 81.040 / 79.413 / 79.229 | 2.23% / 0.23% | 8 | 131072 / 131072 | 2496512 |
| join | 512×512 / 512 | 512 | 303.294 / 306.687 / 307.528 | -1.40% / -0.27% | 8 | 1048576 / 1048576 | 5249024 |
| join | 512×512 / 512 | 4096 | 1597.901 / 1646.705 / 1689.221 | -5.71% / -2.58% | 8 | 8388608 / 8388608 | 27269120 |

## Medium CUDA graph downloads

The 512-row 128×512 fork on black took 193.185 µs, saving 13.53% against
#114 and 20.27% against #115. Its four kernels, 262,144 bytes uploaded,
1,179,648 bytes downloaded and 1,739,520 logical device bytes stayed
constant. CUDA now reuses a pinned host buffer for each 64 KiB through
1 MiB download. It waits for DMA and copies the prefix into the caller's
buffer. This adds one host copy and up to 1 MiB of pinned host storage
per Device. Failed pinning falls back to the ordinary read. Cold
allocation is outside the timed warm calls.

### Where the 8.45% difference arose

The saved sweep medians in µs were 219.602, 239.617 and 223.420 for
#114 and 242.295, 223.116 and 243.773 for #115. Both sets contain
faster and slower runs. All transfers in this case exceed the 16 KiB
limit changed in #115. To locate the variation, we traced three full
sweeps of **one #115 binary** on black (RTX 4070 Ti SUPER, CPU core 2).
Nsight Systems recorded these medians for the 21 measured calls per
sweep. The API return delay starts at completion of the first GPU
download and ends when the host copy API returns. It overlaps the gap
between the first download ending and the second starting.

| Sweep | Traced wall µs | Kernel sum µs | First D2H µs | API return delay µs | Gap µs | Second D2H µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 245.287 | 22.880 | 63.454 | 80.158 | 84.254 | 6.687 |
| 2 | 254.221 | 22.848 | 63.774 | 91.795 | 95.870 | 6.240 |
| 3 | 234.742 | 22.880 | 60.479 | 75.670 | 79.710 | 6.336 |

The slowest and fastest sweeps differ by 19.479 µs. The host delay
after the 1 MiB transfer differs by 16.125 µs and the transfer itself
by 3.295 µs. Independently aggregated medians are approximate components.
This reproduces the magnitude and localizes the variation to the first
pageable read. The historical timings lack driver traces, so they cannot
establish the exact cause of each run or a causal regression from #115.

In separate 1,000-call probes, untraced latency fell from 222.067 to
192.432 µs. With tracing, the first DMA fell from 63.040 to 55.647 µs
and the gap to the next DMA from 80.640 to 62.623 µs. The latter includes
the new CPU copy. Pinned submission can return before DMA completes.
The signed return delta in the [profiles](history/fork-graph/profiles.csv.gz)
can therefore be negative. Only elapsed_ns comes from independent
untraced probes. It is empty for the three traced full sweeps.

### Scope and reproduction

The [first](history/fork-graph/regions.csv.gz),
[second](history/fork-graph/regions2.csv.gz) and
[third](history/fork-graph/regions3.csv.gz) sweeps follow the
[#113 protocol](#automatic-fusion-discovery-and-plan-reuse).
Each version uses the median of three 21-call medians. Replaying
the #114 and #115 archives verifies the same choices, kernel order,
transfer bytes and logical device peak in every case. The
[warm trace](history/fork-graph/kernels.csv) totals 272 launches,
50,292,664 bytes H2D and 61,077,688 bytes D2H for one call per shape.
The largest logical device peak was 27,269,120 bytes.

Of 20 cases with at least one eligible output, 16 improved against
#115. Median savings were 3.76% and the worst slowdown was 1.75%.
Across all 50 cases, 42 improved over #114 (median 1.63%) and 36 over
#115 (median 0.60%). The largest slowdown against #115 was 9.03% for
the 64-row 512×128 join with a 32 KiB output outside the changed range.
That case was 0.72% slower than #114.

Run `python3 -B benchmarks/performance/fork_graph.py` for offline replay.
For new data use the #113 commands above for the new binary, then the
[isolated probe commands](#replay-and-comparison) with BEFORE built
from #115 plus the example flag in this change. Replace `--probe-join`
with `--probe-fork-512`. Drop 24 of 1,024 isolated calls. For the three
diagnostic sweeps and extraction run the following with the same output
directory.

```bash
for i in 1 2 3; do
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/full$i" \
        taskset -c 2 "$BEFORE" --auto-regions "$out/pairs.csv" > "$out/full$i.log" 2>&1
done
python3 -B benchmarks/performance/fork_graph.py "$out"
```

Positive savings indicate less time. Resource columns apply to all three versions.

| Graph | K×N / M | Rows | µs #114 / #115 / #117 | Saved vs #114 / #115 | Launches | H2D / D2H bytes | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 64×64 / 64 | 1 | 21.367 / 21.468 / 21.339 | 0.13% / 0.60% | 3 | 256 / 512 | 34304 |
| fork | 64×64 / 64 | 8 | 22.164 / 22.248 / 22.065 | 0.45% / 0.82% | 3 | 2048 / 4096 | 39680 |
| fork | 64×64 / 64 | 64 | 42.049 / 40.081 / 40.291 | 4.18% / -0.52% | 4 | 16384 / 32768 | 82688 |
| fork | 64×64 / 64 | 512 | 78.341 / 78.729 / 78.207 | 0.17% / 0.66% | 3 | 131072 / 262144 | 426752 |
| fork | 64×64 / 64 | 4096 | 394.414 / 406.726 / 343.133 | 13.00% / 15.64% | 3 | 1048576 / 2097152 | 3179264 |
| fork | 128×512 / 64 | 1 | 22.468 / 22.653 / 22.239 | 1.02% / 1.83% | 3 | 512 / 2304 | 300544 |
| fork | 128×512 / 64 | 8 | 30.283 / 26.043 / 26.462 | 12.62% / -1.61% | 3 | 4096 / 18432 | 320256 |
| fork | 128×512 / 64 | 64 | 55.735 / 58.782 / 57.750 | -3.62% / 1.76% | 5 | 32768 / 147456 | 592640 |
| fork | 128×512 / 64 | 512 | 223.420 / 242.295 / 193.185 | 13.53% / 20.27% | 4 | 262144 / 1179648 | 1739520 |
| fork | 128×512 / 64 | 4096 | 1135.789 / 1153.390 / 1120.298 | 1.36% / 2.87% | 5 | 2097152 / 9437184 | 19172096 |
| fork | 512×128 / 64 | 1 | 23.892 / 23.800 / 23.742 | 0.63% / 0.24% | 3 | 2048 / 768 | 400128 |
| fork | 512×128 / 64 | 8 | 29.035 / 25.705 / 25.597 | 11.84% / 0.42% | 3 | 16384 / 6144 | 428800 |
| fork | 512×128 / 64 | 64 | 63.364 / 63.576 / 62.880 | 0.76% / 1.09% | 5 | 131072 / 49152 | 658176 |
| fork | 512×128 / 64 | 512 | 189.791 / 192.964 / 175.878 | 7.33% / 8.85% | 5 | 1048576 / 393216 | 2493184 |
| fork | 512×128 / 64 | 4096 | 978.517 / 985.170 / 959.943 | 1.90% / 2.56% | 5 | 8388608 / 3145728 | 17173248 |
| fork | 127×255 / 64 | 1 | 22.916 / 22.913 / 22.861 | 0.24% / 0.23% | 3 | 508 / 1276 | 165620 |
| fork | 127×255 / 64 | 8 | 28.339 / 24.690 / 24.774 | 12.58% / -0.34% | 3 | 4064 / 10208 | 178108 |
| fork | 127×255 / 64 | 64 | 53.742 / 53.917 / 54.232 | -0.91% / -0.58% | 5 | 32512 / 81664 | 326908 |
| fork | 127×255 / 64 | 512 | 152.232 / 142.232 / 121.919 | 19.91% / 14.28% | 5 | 260096 / 653312 | 1468412 |
| fork | 127×255 / 64 | 4096 | 761.018 / 764.452 / 742.502 | 2.43% / 2.87% | 5 | 2080768 / 5226496 | 10600444 |
| fork | 512×512 / 64 | 1 | 23.974 / 24.094 / 23.867 | 0.45% / 0.94% | 3 | 2048 / 2304 | 1188352 |
| fork | 512×512 / 64 | 8 | 33.606 / 29.430 / 29.363 | 12.63% / 0.23% | 3 | 16384 / 18432 | 1218816 |
| fork | 512×512 / 64 | 64 | 79.271 / 79.222 / 80.604 | -1.68% / -1.74% | 5 | 131072 / 147456 | 1577216 |
| fork | 512×512 / 64 | 512 | 306.478 / 306.770 / 289.067 | 5.68% / 5.77% | 5 | 1048576 / 1179648 | 4329728 |
| fork | 512×512 / 64 | 4096 | 1675.684 / 1688.132 / 1671.257 | 0.26% / 1.00% | 5 | 8388608 / 9437184 | 26349824 |
| join | 64×64 / 64 | 1 | 23.608 / 23.599 / 23.491 | 0.50% / 0.46% | 6 | 256 / 256 | 34304 |
| join | 64×64 / 64 | 8 | 24.152 / 24.109 / 24.064 | 0.36% / 0.19% | 6 | 2048 / 2048 | 39680 |
| join | 64×64 / 64 | 64 | 48.326 / 40.142 / 39.473 | 18.32% / 1.67% | 7 | 16384 / 16384 | 82688 |
| join | 64×64 / 64 | 512 | 66.307 / 63.845 / 64.961 | 2.03% / -1.75% | 6 | 131072 / 131072 | 426752 |
| join | 64×64 / 64 | 4096 | 271.739 / 269.871 / 250.857 | 7.68% / 7.05% | 6 | 1048576 / 1048576 | 3179264 |
| join | 128×512 / 512 | 1 | 27.944 / 27.884 / 27.707 | 0.85% / 0.63% | 6 | 512 / 2048 | 535040 |
| join | 128×512 / 512 | 8 | 32.360 / 31.947 / 32.446 | -0.27% / -1.56% | 6 | 4096 / 16384 | 578048 |
| join | 128×512 / 512 | 64 | 67.631 / 65.952 / 66.147 | 2.19% / -0.30% | 8 | 32768 / 131072 | 922112 |
| join | 128×512 / 512 | 512 | 229.098 / 230.839 / 208.720 | 8.89% / 9.58% | 8 | 262144 / 1048576 | 3674624 |
| join | 128×512 / 512 | 4096 | 971.257 / 971.250 / 978.827 | -0.78% / -0.78% | 7 | 2097152 / 8388608 | 25694720 |
| join | 512×128 / 128 | 1 | 26.513 / 26.474 / 26.452 | 0.23% / 0.08% | 6 | 2048 / 512 | 531456 |
| join | 512×128 / 128 | 8 | 31.794 / 28.181 / 28.183 | 11.36% / -0.01% | 6 | 16384 / 4096 | 560128 |
| join | 512×128 / 128 | 64 | 70.001 / 64.661 / 70.502 | -0.72% / -9.03% | 8 | 131072 / 32768 | 789504 |
| join | 512×128 / 128 | 512 | 172.442 / 178.784 / 166.696 | 3.33% / 6.76% | 8 | 1048576 / 262144 | 2624512 |
| join | 512×128 / 128 | 4096 | 847.701 / 846.689 / 858.337 | -1.25% / -1.38% | 8 | 8388608 / 2097152 | 17304576 |
| join | 127×255 / 255 | 1 | 26.966 / 26.850 / 26.845 | 0.45% / 0.02% | 6 | 508 / 1020 | 264688 |
| join | 127×255 / 255 | 8 | 30.691 / 28.815 / 28.975 | 5.59% / -0.56% | 6 | 4064 / 8160 | 286108 |
| join | 127×255 / 255 | 64 | 53.217 / 51.384 / 51.173 | 3.84% / 0.41% | 8 | 32512 / 65280 | 457468 |
| join | 127×255 / 255 | 512 | 160.528 / 152.756 / 120.087 | 25.19% / 21.39% | 8 | 260096 / 522240 | 1828348 |
| join | 127×255 / 255 | 4096 | 633.490 / 628.975 / 611.420 | 3.48% / 2.79% | 7 | 2080768 / 4177920 | 12795388 |
| join | 512×512 / 512 | 1 | 29.418 / 29.391 / 29.213 | 0.70% / 0.61% | 6 | 2048 / 2048 | 2109440 |
| join | 512×512 / 512 | 8 | 43.894 / 36.889 / 36.705 | 16.38% / 0.50% | 6 | 16384 / 16384 | 2152448 |
| join | 512×512 / 512 | 64 | 79.413 / 79.229 / 80.054 | -0.81% / -1.04% | 8 | 131072 / 131072 | 2496512 |
| join | 512×512 / 512 | 512 | 306.687 / 307.528 / 293.228 | 4.39% / 4.65% | 8 | 1048576 / 1048576 | 5249024 |
| join | 512×512 / 512 | 4096 | 1646.705 / 1689.221 / 1640.356 | 0.39% / 2.89% | 8 | 8388608 / 8388608 | 27269120 |

## Wide input join

On black the 64-row 512×128 join took 64.270 µs, down 8.84% from
#117 (70.502 µs) and 0.60% from #115 (64.661 µs). All three launched
eight kernels, uploaded 131,072 bytes, downloaded 32,768 bytes and
peaked at 789,504 logical GPU bytes. The small difference from #115
is within the spread of the historical runs. The clearest benefit
is fewer slow calls.

### Locating the delay

The saved #115 sweep medians were 64.661, 68.332 and 62.782 µs.
The #117 medians were 69.137, 71.212 and 70.502 µs. Both archives
contain faster and slower calls. This 32 KiB read falls below #117's
64 KiB pinned readback threshold. Historical timings alone cannot
attribute the change in the frequency of slow calls to that PR.

Nsight Systems on black (RTX 4070 Ti SUPER, CPU core 2) changed the
timing distribution. To isolate the delay we also timed allocation
and upload submission, upload wait, output copy API and final read
wait with host timers in three independent runs of the #117 probe.
For each run, split the [calls](history/wide-join/phases.csv.gz) at
67 µs, between the two clusters. Medians below are in µs.

| Run | Fast / slow count | Wall fast / slow | Upload wait fast / slow | D2H API fast / slow | Final wait fast / slow |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 225 / 775 | 64.512 / 71.901 | 8.870 / 8.864 | 27.905 / 35.662 | 0.425 / 0.425 |
| 2 | 121 / 879 | 63.002 / 70.066 | 8.837 / 8.853 | 26.587 / 34.269 | 0.422 / 0.421 |
| 3 | 102 / 898 | 62.888 / 69.978 | 8.837 / 8.853 | 26.771 / 34.314 | 0.436 / 0.435 |

The extra 7.54–7.76 µs occurs inside the pageable read behind queued
work. Driver internals remain unknown. The [six controls](history/wide-join/controls.csv.gz)
crossed two input strategies and three output strategies using the same
#117 kernels. Each cell gives the untraced median in µs and mode number.

| 128 KiB upload | Ordinary read | Wait before read | Pinned readback |
| --- | ---: | ---: | ---: |
| Blocking | 71.167 (0) | 64.962 (2) | 68.570 (4) |
| Queued with staging | 70.796 (1) | 72.136 (3) | 70.849 (5) |

The upload staging limit stays at 16 KiB. The read waits for producers
before requesting a small pageable copy. Neither pinned host capacity
nor logical device memory increases.

### Softmax experiment

The two warp Softmax calls each took 1.600 µs. Keeping 16 values per
lane through the two reductions increased this to 1.696 µs. Keeping
four for lines up to 128 elements avoids reloading inputs and computing
exponentials twice. Wider lines retain the previous loops. The
[measurements](history/wide-join/softmax.csv.gz) include the original
path, the read wait alone, the rejected 16-value experiment and the
final path.

| Isolated probe | Untraced µs | Calls ≥67 µs | Traced µs | Kernel sum µs | Each Softmax µs | H2D / D2H µs | D2H API µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [#117](history/wide-join/before_profile.csv.gz) | 70.316 | 782/1000 | 71.388 | 27.424 | 1.600 | 6.528 / 1.920 | 18.505 |
| [#118](history/wide-join/after_profile.csv.gz) | 64.726 | 10/1000 | 72.954 | 26.848 | 1.312 | 6.528 / 1.920 | 10.479 |

Nsight shows the same DMA durations and a shorter copy API. Part of
the wait moves to the preceding synchronization. Traced wall time
increased 1.566 µs. Use the independent untraced runs for latency.
The elapsed_ns column is from these runs. Its trial index does not
identify the same invocation in the trace.

### Coverage and replay

The final policy waits before all pageable downloads below the
64 KiB pinned cutoff. Of four cases with an output above 16 KiB and
below 64 KiB, two improved over #117 and two slowed down. The 64-row
512×128 fork took 2.83% longer. Across 50 cases, 37 improved over #115
(median saving 0.95%, worst slowdown 1.73%). Against #117, 24 improved
and the median time increased 0.02%. The worst slowdown was 2.98%
for the 512-row 128×512 join.

The [first](history/wide-join/regions.csv.gz),
[second](history/wide-join/regions2.csv.gz) and
[third](history/wide-join/regions3.csv.gz) sweeps use the
[#113 protocol](#automatic-fusion-discovery-and-plan-reuse).
For each version take the median of the three 21-call medians.
The [warm activity](history/wide-join/kernels.csv) matches both
archives in every case, including fusion choices and kernel order.
One warm call per case totals 272 launches, 50,292,664 bytes H2D
and 61,077,688 bytes D2H. Maximum logical GPU peak was 27,269,120
bytes. Resource columns apply to all three versions.

Run `python3 -B benchmarks/performance/wide_join.py` for offline replay.
For fresh sweeps use the #113 commands, then the
[probe commands](#replay-and-comparison) with #117 plus the new
example flag as BEFORE. Replace `--probe-join` with `--probe-wide-join`.
Drop the first 24 of 1,024 calls. The optional raw extraction command
`python3 -B benchmarks/performance/wide_join.py "$out"` also expects
the following diagnostic runs in that directory.

- Record the same probe as after.csv and after.sqlite in subdirectories
  drain (commit 73bb0d9) and sixteen (1e13ad6) for the two intermediate
  kernel experiments.
- Record mode0.csv through mode5.csv using the six untraced combinations
  above. Odd modes stage the 128 KiB input. Modes 2 and 3 pre-synchronize
  the 32 KiB read. Modes 4 and 5 use the pinned output path instead.
- For t0.csv through t2.csv, time the four host intervals above in the
  #117 probe with Instant. Store durations in ns as a JSON array per
  call in p0 through p2 after stopping the wall timer.

| Graph | K×N / M | Rows | µs #115 / #117 / #118 | Saved vs #115 / #117 | Launches | H2D / D2H bytes | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 64×64 / 64 | 1 | 21.468 / 21.339 / 21.524 | -0.26% / -0.87% | 3 | 256 / 512 | 34304 |
| fork | 64×64 / 64 | 8 | 22.248 / 22.065 / 21.985 | 1.18% / 0.36% | 3 | 2048 / 4096 | 39680 |
| fork | 64×64 / 64 | 64 | 40.081 / 40.291 / 40.195 | -0.28% / 0.24% | 4 | 16384 / 32768 | 82688 |
| fork | 64×64 / 64 | 512 | 78.729 / 78.207 / 75.310 | 4.34% / 3.70% | 3 | 131072 / 262144 | 426752 |
| fork | 64×64 / 64 | 4096 | 406.726 / 343.133 / 342.451 | 15.80% / 0.20% | 3 | 1048576 / 2097152 | 3179264 |
| fork | 128×512 / 64 | 1 | 22.653 / 22.239 / 22.339 | 1.39% / -0.45% | 3 | 512 / 2304 | 300544 |
| fork | 128×512 / 64 | 8 | 26.043 / 26.462 / 25.962 | 0.31% / 1.89% | 3 | 4096 / 18432 | 320256 |
| fork | 128×512 / 64 | 64 | 58.782 / 57.750 / 57.360 | 2.42% / 0.68% | 5 | 32768 / 147456 | 592640 |
| fork | 128×512 / 64 | 512 | 242.295 / 193.185 / 196.318 | 18.98% / -1.62% | 4 | 262144 / 1179648 | 1739520 |
| fork | 128×512 / 64 | 4096 | 1153.390 / 1120.298 / 1116.559 | 3.19% / 0.33% | 5 | 2097152 / 9437184 | 19172096 |
| fork | 512×128 / 64 | 1 | 23.800 / 23.742 / 23.775 | 0.11% / -0.14% | 3 | 2048 / 768 | 400128 |
| fork | 512×128 / 64 | 8 | 25.705 / 25.597 / 25.519 | 0.72% / 0.30% | 3 | 16384 / 6144 | 428800 |
| fork | 512×128 / 64 | 64 | 63.576 / 62.880 / 64.661 | -1.71% / -2.83% | 5 | 131072 / 49152 | 658176 |
| fork | 512×128 / 64 | 512 | 192.964 / 175.878 / 178.154 | 7.68% / -1.29% | 5 | 1048576 / 393216 | 2493184 |
| fork | 512×128 / 64 | 4096 | 985.170 / 959.943 / 957.017 | 2.86% / 0.30% | 5 | 8388608 / 3145728 | 17173248 |
| fork | 127×255 / 64 | 1 | 22.913 / 22.861 / 22.958 | -0.20% / -0.42% | 3 | 508 / 1276 | 165620 |
| fork | 127×255 / 64 | 8 | 24.690 / 24.774 / 24.939 | -1.01% / -0.67% | 3 | 4064 / 10208 | 178108 |
| fork | 127×255 / 64 | 64 | 53.917 / 54.232 / 54.201 | -0.53% / 0.06% | 5 | 32512 / 81664 | 326908 |
| fork | 127×255 / 64 | 512 | 142.232 / 121.919 / 124.505 | 12.46% / -2.12% | 5 | 260096 / 653312 | 1468412 |
| fork | 127×255 / 64 | 4096 | 764.452 / 742.502 / 747.275 | 2.25% / -0.64% | 5 | 2080768 / 5226496 | 10600444 |
| fork | 512×512 / 64 | 1 | 24.094 / 23.867 / 24.068 | 0.11% / -0.84% | 3 | 2048 / 2304 | 1188352 |
| fork | 512×512 / 64 | 8 | 29.430 / 29.363 / 29.305 | 0.42% / 0.20% | 3 | 16384 / 18432 | 1218816 |
| fork | 512×512 / 64 | 64 | 79.222 / 80.604 / 76.398 | 3.56% / 5.22% | 5 | 131072 / 147456 | 1577216 |
| fork | 512×512 / 64 | 512 | 306.770 / 289.067 / 292.508 | 4.65% / -1.19% | 5 | 1048576 / 1179648 | 4329728 |
| fork | 512×512 / 64 | 4096 | 1688.132 / 1671.257 / 1680.519 | 0.45% / -0.55% | 5 | 8388608 / 9437184 | 26349824 |
| join | 64×64 / 64 | 1 | 23.599 / 23.491 / 23.267 | 1.41% / 0.95% | 6 | 256 / 256 | 34304 |
| join | 64×64 / 64 | 8 | 24.109 / 24.064 / 23.864 | 1.02% / 0.83% | 6 | 2048 / 2048 | 39680 |
| join | 64×64 / 64 | 64 | 40.142 / 39.473 / 38.938 | 3.00% / 1.36% | 7 | 16384 / 16384 | 82688 |
| join | 64×64 / 64 | 512 | 63.845 / 64.961 / 64.485 | -1.00% / 0.73% | 6 | 131072 / 131072 | 426752 |
| join | 64×64 / 64 | 4096 | 269.871 / 250.857 / 255.597 | 5.29% / -1.89% | 6 | 1048576 / 1048576 | 3179264 |
| join | 128×512 / 512 | 1 | 27.884 / 27.707 / 27.758 | 0.45% / -0.18% | 6 | 512 / 2048 | 535040 |
| join | 128×512 / 512 | 8 | 31.947 / 32.446 / 31.946 | 0.00% / 1.54% | 6 | 4096 / 16384 | 578048 |
| join | 128×512 / 512 | 64 | 65.952 / 66.147 / 63.466 | 3.77% / 4.05% | 8 | 32768 / 131072 | 922112 |
| join | 128×512 / 512 | 512 | 230.839 / 208.720 / 214.931 | 6.89% / -2.98% | 8 | 262144 / 1048576 | 3674624 |
| join | 128×512 / 512 | 4096 | 971.250 / 978.827 / 979.447 | -0.84% / -0.06% | 7 | 2097152 / 8388608 | 25694720 |
| join | 512×128 / 128 | 1 | 26.474 / 26.452 / 25.966 | 1.92% / 1.84% | 6 | 2048 / 512 | 531456 |
| join | 512×128 / 128 | 8 | 28.181 / 28.183 / 27.683 | 1.77% / 1.77% | 6 | 16384 / 4096 | 560128 |
| join | 512×128 / 128 | 64 | 64.661 / 70.502 / 64.270 | 0.60% / 8.84% | 8 | 131072 / 32768 | 789504 |
| join | 512×128 / 128 | 512 | 178.784 / 166.696 / 166.844 | 6.68% / -0.09% | 8 | 1048576 / 262144 | 2624512 |
| join | 512×128 / 128 | 4096 | 846.689 / 858.337 / 847.030 | -0.04% / 1.32% | 8 | 8388608 / 2097152 | 17304576 |
| join | 127×255 / 255 | 1 | 26.850 / 26.845 / 26.851 | -0.00% / -0.02% | 6 | 508 / 1020 | 264688 |
| join | 127×255 / 255 | 8 | 28.815 / 28.975 / 28.777 | 0.13% / 0.68% | 6 | 4064 / 8160 | 286108 |
| join | 127×255 / 255 | 64 | 51.384 / 51.173 / 52.274 | -1.73% / -2.15% | 8 | 32512 / 65280 | 457468 |
| join | 127×255 / 255 | 512 | 152.756 / 120.087 / 121.022 | 20.77% / -0.78% | 8 | 260096 / 522240 | 1828348 |
| join | 127×255 / 255 | 4096 | 628.975 / 611.420 / 611.490 | 2.78% / -0.01% | 7 | 2080768 / 4177920 | 12795388 |
| join | 512×512 / 512 | 1 | 29.391 / 29.213 / 29.432 | -0.14% / -0.75% | 6 | 2048 / 2048 | 2109440 |
| join | 512×512 / 512 | 8 | 36.889 / 36.705 / 36.899 | -0.03% / -0.53% | 6 | 16384 / 16384 | 2152448 |
| join | 512×512 / 512 | 64 | 79.229 / 80.054 / 78.524 | 0.89% / 1.91% | 8 | 131072 / 131072 | 2496512 |
| join | 512×512 / 512 | 512 | 307.528 / 293.228 / 293.776 | 4.47% / -0.19% | 8 | 1048576 / 1048576 | 5249024 |
| join | 512×512 / 512 | 4096 | 1689.221 / 1640.356 / 1685.673 | 0.21% / -2.76% | 8 | 8388608 / 8388608 | 27269120 |

## Overlapping large graph downloads

These are the initial #119 results at b1173c7. See the
[revised results and #111 comparison](#comparison-with-111) below
for the increase in queued input capacity.

The 512-row 128×512 join on black took 179.507 µs, saving 14.00%
against #117 and 16.48% against #118. Its eight kernel launches,
262,144 upload bytes, 1,048,576 download bytes and 3,674,624 logical
GPU peak bytes stayed constant. Four 256 KiB transfers replace one
1 MiB download. The CPU copies each completed chunk to the caller
while DMA fills a separate region of the existing pinned allocation.
A partial last chunk is supported. Reads below 512 KiB or above 1 MiB
keep the previous path.

### Diagnosing the historical difference

The three saved medians were 210.957, 207.789 and 208.720 µs for
#117 and 214.931, 220.414 and 212.892 µs for #118. The 6.211 µs
difference between the middle values did not reproduce consistently.
In particular, the 512-element Softmax lines exceed #118's 128-element
specialization and the output uses the same pinned path in both builds.

We ran Nsight Systems on black (RTX 4070 Ti SUPER, core 2) in both
orders. The table gives medians for the 21 retained calls in each
traced sweep. The host interval runs from the final download fence
returning to the next CUDA API call. It includes the CPU copy and
some runtime bookkeeping.

| Order | Traced wall µs | Kernel sum µs | D2H µs | Host interval µs |
| --- | ---: | ---: | ---: | ---: |
| #117 first | 219.718 | 43.680 | 63.648 | 51.616 |
| #118 second | 220.377 | 43.680 | 63.264 | 51.645 |
| #118 first | 223.648 | 43.680 | 64.736 | 53.505 |
| #117 second | 222.062 | 43.680 | 63.648 | 52.133 |

The traced differences were 0.659 and 1.586 µs with identical kernel
totals. The second pair showed variability in both the download and
the host interval. The isolated untraced comparison reversed direction.
The old archives lack per-call timelines. There is insufficient evidence
to attribute the full 2.98% to a code change. The reproducible cost
was about 51 µs of host work following the transfer.

### Isolated probes and chunk selection

Each probe discards 24 of 1,024 calls. In the [chunk experiment](history/large-join/chunks.csv.gz),
128, 256 and 512 KiB chunks gave median untraced latencies of 185.302,
180.137 and 187.218 µs. We chose 256 KiB. The [profile archive](history/large-join/profiles.csv.gz)
pairs independent runs by trial index. Only elapsed_ns comes from the
untraced run. The four full-sweep traces above have no elapsed_ns.
Overlap estimates the time DMA ran during the interval from a later
copy submission returning to the following stream wait starting. That
interval includes the preceding CPU copy. D2H sums all chunk durations.

| Build | Untraced µs | Traced µs | Kernel sum µs | D2H µs | Overlap µs | Final host interval µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #117 | 210.265 | 220.916 | 44.032 | 63.328 | 0 | 50.784 |
| #118 | 208.815 | 220.897 | 44.032 | 63.392 | 0 | 50.633 |
| #119 | 180.087 | 195.380 | 43.968 | 57.568 | 38.644 | 13.107 |

### Shape sweep and replay

All ten cases with a 512 KiB to 1 MiB output improved against #118,
with median savings of 10.33% and minimum savings of 2.54%.
Across all 50 cases, 28 improved against #117 (median saving 0.21%)
and 22 against #118 (median time increase 0.06%). The largest slowdown
was the 64-row 127×255 join, 12.65% against #117 and 10.27% against
#118. Its 65,280-byte output bypasses this change. The cause of that
difference is unresolved.

The [first](history/large-join/regions.csv.gz),
[second](history/large-join/regions2.csv.gz) and
[third](history/large-join/regions3.csv.gz) sweeps follow the
[#113 protocol](#automatic-fusion-discovery-and-plan-reuse). Compare
the median of three 21-call medians with both archives. The
[warm trace](history/large-join/kernels.csv) counts chunks by logical
output size. Every case matches the prior choices, launch order, bytes
and logical GPU peak. Totals for one warm call per case are 272 launches,
50,292,664 bytes H2D and 61,077,688 bytes D2H. The largest device peak
is 27,269,120 bytes. Neither pinned capacity nor device storage grows.

Run `python3 -B benchmarks/performance/large_join.py` for offline replay.
For new data follow the #113 sweep commands and the
[isolated probe commands](#replay-and-comparison) with
`--probe-large-join`. Use release binaries prior (#117), before (#118)
and after (#119), adding just the probe flag on older builds. Name
the isolated CSV, log and SQLite files after each binary. For the chunk
experiment build c128, c256 and c512 with READ_CHUNK set to the indicated
KiB. Run the following from the repository with the binaries in the
output directory.

```bash
for run in prior1 before1 before2 prior2; do
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/$run" \
        taskset -c 2 "$out/${run%?}" --auto-regions "$out/pairs.csv" > "$out/$run.log" 2>&1
done
for size in 128 256 512; do
    taskset -c 2 "$out/c$size" --auto-regions "$out/pairs.csv" --probe-large-join > "$out/c$size.csv"
done
python3 -B benchmarks/performance/large_join.py "$out"
```

| Graph | K×N / M | Rows | µs #117 / #118 / #119 | Saved vs #117 / #118 | Launches | H2D / D2H bytes | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 64×64 / 64 | 1 | 21.339 / 21.524 / 21.455 | -0.54% / 0.32% | 3 | 256 / 512 | 34304 |
| fork | 64×64 / 64 | 8 | 22.065 / 21.985 / 22.081 | -0.07% / -0.44% | 3 | 2048 / 4096 | 39680 |
| fork | 64×64 / 64 | 64 | 40.291 / 40.195 / 39.966 | 0.81% / 0.57% | 4 | 16384 / 32768 | 82688 |
| fork | 64×64 / 64 | 512 | 78.207 / 75.310 / 78.019 | 0.24% / -3.60% | 3 | 131072 / 262144 | 426752 |
| fork | 64×64 / 64 | 4096 | 343.133 / 342.451 / 290.291 | 15.40% / 15.23% | 3 | 1048576 / 2097152 | 3179264 |
| fork | 128×512 / 64 | 1 | 22.239 / 22.339 / 22.526 | -1.29% / -0.84% | 3 | 512 / 2304 | 300544 |
| fork | 128×512 / 64 | 8 | 26.462 / 25.962 / 25.969 | 1.86% / -0.03% | 3 | 4096 / 18432 | 320256 |
| fork | 128×512 / 64 | 64 | 57.750 / 57.360 / 57.372 | 0.65% / -0.02% | 5 | 32768 / 147456 | 592640 |
| fork | 128×512 / 64 | 512 | 193.185 / 196.318 / 164.062 | 15.08% / 16.43% | 4 | 262144 / 1179648 | 1739520 |
| fork | 128×512 / 64 | 4096 | 1120.298 / 1116.559 / 1083.417 | 3.29% / 2.97% | 5 | 2097152 / 9437184 | 19172096 |
| fork | 512×128 / 64 | 1 | 23.742 / 23.775 / 23.913 | -0.72% / -0.58% | 3 | 2048 / 768 | 400128 |
| fork | 512×128 / 64 | 8 | 25.597 / 25.519 / 25.639 | -0.16% / -0.47% | 3 | 16384 / 6144 | 428800 |
| fork | 512×128 / 64 | 64 | 62.880 / 64.661 / 65.928 | -4.85% / -1.96% | 5 | 131072 / 49152 | 658176 |
| fork | 512×128 / 64 | 512 | 175.878 / 178.154 / 177.039 | -0.66% / 0.63% | 5 | 1048576 / 393216 | 2493184 |
| fork | 512×128 / 64 | 4096 | 959.943 / 957.017 / 925.363 | 3.60% / 3.31% | 5 | 8388608 / 3145728 | 17173248 |
| fork | 127×255 / 64 | 1 | 22.861 / 22.958 / 22.893 | -0.14% / 0.28% | 3 | 508 / 1276 | 165620 |
| fork | 127×255 / 64 | 8 | 24.774 / 24.939 / 24.729 | 0.18% / 0.84% | 3 | 4064 / 10208 | 178108 |
| fork | 127×255 / 64 | 64 | 54.232 / 54.201 / 56.389 | -3.98% / -4.04% | 5 | 32512 / 81664 | 326908 |
| fork | 127×255 / 64 | 512 | 121.919 / 124.505 / 122.495 | -0.47% / 1.61% | 5 | 260096 / 653312 | 1468412 |
| fork | 127×255 / 64 | 4096 | 742.502 / 747.275 / 714.570 | 3.76% / 4.38% | 5 | 2080768 / 5226496 | 10600444 |
| fork | 512×512 / 64 | 1 | 23.867 / 24.068 / 24.071 | -0.85% / -0.01% | 3 | 2048 / 2304 | 1188352 |
| fork | 512×512 / 64 | 8 | 29.363 / 29.305 / 30.127 | -2.60% / -2.80% | 3 | 16384 / 18432 | 1218816 |
| fork | 512×512 / 64 | 64 | 80.604 / 76.398 / 80.197 | 0.50% / -4.97% | 5 | 131072 / 147456 | 1577216 |
| fork | 512×512 / 64 | 512 | 289.067 / 292.508 / 260.016 | 10.05% / 11.11% | 5 | 1048576 / 1179648 | 4329728 |
| fork | 512×512 / 64 | 4096 | 1671.257 / 1680.519 / 1637.910 | 2.00% / 2.54% | 5 | 8388608 / 9437184 | 26349824 |
| join | 64×64 / 64 | 1 | 23.491 / 23.267 / 23.360 | 0.56% / -0.40% | 6 | 256 / 256 | 34304 |
| join | 64×64 / 64 | 8 | 24.064 / 23.864 / 23.823 | 1.00% / 0.17% | 6 | 2048 / 2048 | 39680 |
| join | 64×64 / 64 | 64 | 39.473 / 38.938 / 39.238 | 0.60% / -0.77% | 7 | 16384 / 16384 | 82688 |
| join | 64×64 / 64 | 512 | 64.961 / 64.485 / 65.158 | -0.30% / -1.04% | 6 | 131072 / 131072 | 426752 |
| join | 64×64 / 64 | 4096 | 250.857 / 255.597 / 223.684 | 10.83% / 12.49% | 6 | 1048576 / 1048576 | 3179264 |
| join | 128×512 / 512 | 1 | 27.707 / 27.758 / 27.897 | -0.69% / -0.50% | 6 | 512 / 2048 | 535040 |
| join | 128×512 / 512 | 8 | 32.446 / 31.946 / 32.124 | 0.99% / -0.56% | 6 | 4096 / 16384 | 578048 |
| join | 128×512 / 512 | 64 | 66.147 / 63.466 / 66.131 | 0.02% / -4.20% | 8 | 32768 / 131072 | 922112 |
| join | 128×512 / 512 | 512 | 208.720 / 214.931 / 179.507 | 14.00% / 16.48% | 8 | 262144 / 1048576 | 3674624 |
| join | 128×512 / 512 | 4096 | 978.827 / 979.447 / 976.068 | 0.28% / 0.34% | 7 | 2097152 / 8388608 | 25694720 |
| join | 512×128 / 128 | 1 | 26.452 / 25.966 / 25.989 | 1.75% / -0.09% | 6 | 2048 / 512 | 531456 |
| join | 512×128 / 128 | 8 | 28.183 / 27.683 / 27.666 | 1.83% / 0.06% | 6 | 16384 / 4096 | 560128 |
| join | 512×128 / 128 | 64 | 70.502 / 64.270 / 64.394 | 8.66% / -0.19% | 8 | 131072 / 32768 | 789504 |
| join | 512×128 / 128 | 512 | 166.696 / 166.844 / 166.992 | -0.18% / -0.09% | 8 | 1048576 / 262144 | 2624512 |
| join | 512×128 / 128 | 4096 | 858.337 / 847.030 / 848.748 | 1.12% / -0.20% | 8 | 8388608 / 2097152 | 17304576 |
| join | 127×255 / 255 | 1 | 26.845 / 26.851 / 26.902 | -0.21% / -0.19% | 6 | 508 / 1020 | 264688 |
| join | 127×255 / 255 | 8 | 28.975 / 28.777 / 29.006 | -0.11% / -0.80% | 6 | 4064 / 8160 | 286108 |
| join | 127×255 / 255 | 64 | 51.173 / 52.274 / 57.644 | -12.65% / -10.27% | 8 | 32512 / 65280 | 457468 |
| join | 127×255 / 255 | 512 | 120.087 / 121.022 / 119.938 | 0.12% / 0.90% | 8 | 260096 / 522240 | 1828348 |
| join | 127×255 / 255 | 4096 | 611.420 / 611.490 / 606.760 | 0.76% / 0.77% | 7 | 2080768 / 4177920 | 12795388 |
| join | 512×512 / 512 | 1 | 29.213 / 29.432 / 29.489 | -0.94% / -0.19% | 6 | 2048 / 2048 | 2109440 |
| join | 512×512 / 512 | 8 | 36.705 / 36.899 / 36.999 | -0.80% / -0.27% | 6 | 16384 / 16384 | 2152448 |
| join | 512×512 / 512 | 64 | 80.054 / 78.524 / 80.362 | -0.38% / -2.34% | 8 | 131072 / 131072 | 2496512 |
| join | 512×512 / 512 | 512 | 293.228 / 293.776 / 265.736 | 9.38% / 9.54% | 8 | 1048576 / 1048576 | 5249024 |
| join | 512×512 / 512 | 4096 | 1640.356 / 1685.673 / 1652.596 | -0.75% / 1.96% | 8 | 8388608 / 8388608 | 27269120 |

## Comparison with 111

The revised #119 (d5cd56a) queues varying inputs through 32 KiB.
This adds at most 16 KiB of pinned host capacity per Device. The
65,280-byte output of the 64-row 127×255 join is too small for
chunked downloads, but its 32,512-byte input now qualifies for staging.
The original #119, the revision and the two historical baselines are
kept separately.

| Join | #111 | #117 | #118 | Initial #119 | Revised #119 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 rows, 127×255, µs | 55.485 | 51.173 | 52.274 | 57.644 | 51.709 |
| 512 rows, 128×512, µs | 246.949 | 208.720 | 214.931 | 179.507 | 180.629 |

### What changed during review

Eight isolated experiments combined queued upload (bit 0), a wait
before download (bit 1) and pinned readback (bit 2). Each timed
1,000 calls after 24 warmups. Modes 0 through 7 took 53.575, 53.973,
54.367, 50.565, 50.681, 55.375, 51.711 and 50.789 µs respectively.
Changing mode 2 to mode 3 preserves the output policy. In a separate
production probe, 13 of 1,000 calls reached 55 µs against 132 in
the mode 2 control. The [control](history/review119/review/base_profile.csv.gz)
and [revision](history/review119/revised/new_profile.csv.gz) traces
both show 18.688 µs of kernel work. The time from upload completion
to first kernel fell from 5.088 to 4.736 µs. The original 10–13%
difference varied across runs. These measurements do not establish
that splitting large downloads caused it.

An additional four rounds rotated build order to check run variability.
A, B, C and D denote #117, #118, initial #119 and revised #119. Orders
were ABDC, BCAD, CDBA and DACB. Each entry is the median of four
21-call medians. These checks are separate from the three-sweep tables.

| Join | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| 64 rows, 127×255, µs | 52.310 | 55.674 | 54.802 | 51.410 |
| 512 rows, 128×512, µs | 207.666 | 208.334 | 180.229 | 179.557 |

Against the saved #117 and #118 sweeps, the largest slowdown across
50 cases fell to 3.84% and 4.64%. In the four rotated rounds those
maxima were 2.01% and 2.77%. All ten cases with chunked downloads
improved against saved #118, with a median saving of 10.80%.

### Branch suite and original placement suite

The #111 archive predates the 50 branch cases. We built b00d1ee
with a [standalone example](compat/regions111.rs) using the same inputs,
128 MiB budget, CPU checks and warm weights on black, core 2. It uses
the #111 session and default fusion. The revision uses prepared plans
and per-region selection. The comparison includes these scheduling
differences. Of 50 cases, 49 improved, with median savings of 14.62%.
The 4,096-row 512×128 join increased 0.04%. Total launches fell from
273 to 272. Transfers matched in every case. Maximum logical device
peak remained 27,269,120 bytes.

We also ran the original 80 placement cases with the
[saved calibration](history/placement-variance/calibration.csv).
All placements matched. The GPU subset improved in 32 of 37 cases
(median saving 5.09%). The CPU subset improved in 11 of 43 cases
(median increase 2.09%). Overall, 43 of 80 improved with median
savings of 0.41%. Total launches stayed at 55 and maximum logical
peak stayed at 33,558,528 bytes.

The largest historical slowdown was one-row 512×128 CPU SiLU
(4.489 to 5.765 µs, 28.43%). Four alternating rounds on the same
host reversed that result (5.449 to 4.459 µs). The 80-case median
increased 0.02% in those rounds. One-row CPU sigmoid at 512×512
increased 15.22% across the four rounds, with different weight
alignments. Two runs of the #111 placement probe per build gave the
following session medians at matched offsets (744 samples per cell).
The remaining 3.5–4.0% increase deserves separate CPU investigation.

| Weight offset mod 64 | #111 µs | Revised #119 µs |
| ---: | ---: | ---: |
| 0 | 7.883 | 8.178 |
| 16 | 9.833 | 10.190 |
| 32 | 7.872 | 8.185 |
| 48 | 9.869 | 10.212 |

### Reproduction and tables

Run `python3 -B benchmarks/performance/compare111.py` to replay the
[archived measurements](history/review119/revised/kernels.csv).
For a fresh #111 branch run copy the standalone example to
`tensor-engine-cuda/examples/regions111.rs` at b00d1ee, build with
`cargo build --release --locked -p tensor-engine-cuda --example regions111`
and use the #113 core binding, three CSV names and Nsight flags.
Run without arguments for timing and with `--trace` for activity.
Use the #113 automatic sweep for the revision. For placement follow
the #111 commands starting from the saved calibration. The new
isolated join flag is `--probe-odd-join`.

The first table compares the 50 branch cases and the second the 80
placement cases. Launches and peaks are shown in version order.
The last table compares the revision with #117 and #118. Resource
columns there apply to all three builds. Positive savings mean less time.

### Branch cases against #111

| Graph | Shape | Rows | µs #111 / #119 | Saved | Launches | Peak bytes | H2D / D2H bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| fork | 64×64 / 64 | 1 | 23.719 / 21.526 | 9.25% | 3 / 3 | 34304 / 34304 | 256 / 512 |
| fork | 64×64 / 64 | 8 | 31.653 / 22.178 | 29.93% | 3 / 3 | 39680 / 39680 | 2048 / 4096 |
| fork | 64×64 / 64 | 64 | 46.647 / 39.961 | 14.33% | 3 / 4 | 82688 / 82688 | 16384 / 32768 |
| fork | 64×64 / 64 | 512 | 77.995 / 75.047 | 3.78% | 3 / 3 | 426752 / 426752 | 131072 / 262144 |
| fork | 64×64 / 64 | 4096 | 387.242 / 290.414 | 25.00% | 3 / 3 | 3179264 / 3179264 | 1048576 / 2097152 |
| fork | 128×512 / 64 | 1 | 31.530 / 22.398 | 28.96% | 3 / 3 | 300544 / 300544 | 512 / 2304 |
| fork | 128×512 / 64 | 8 | 35.048 / 26.636 | 24.00% | 3 / 3 | 320256 / 320256 | 4096 / 18432 |
| fork | 128×512 / 64 | 64 | 58.968 / 50.176 | 14.91% | 5 / 5 | 592640 / 592640 | 32768 / 147456 |
| fork | 128×512 / 64 | 512 | 237.656 / 164.948 | 30.59% | 5 / 4 | 2657024 / 1739520 | 262144 / 1179648 |
| fork | 128×512 / 64 | 4096 | 1131.203 / 1079.380 | 4.58% | 5 / 5 | 19172096 / 19172096 | 2097152 / 9437184 |
| fork | 512×128 / 64 | 1 | 31.491 / 23.816 | 24.37% | 3 / 3 | 400128 / 400128 | 2048 / 768 |
| fork | 512×128 / 64 | 8 | 33.041 / 25.596 | 22.53% | 3 / 3 | 428800 / 428800 | 16384 / 6144 |
| fork | 512×128 / 64 | 64 | 66.513 / 64.847 | 2.50% | 5 / 5 | 658176 / 658176 | 131072 / 49152 |
| fork | 512×128 / 64 | 512 | 191.602 / 175.634 | 8.33% | 5 / 5 | 2493184 / 2493184 | 1048576 / 393216 |
| fork | 512×128 / 64 | 4096 | 977.383 / 927.502 | 5.10% | 5 / 5 | 17173248 / 17173248 | 8388608 / 3145728 |
| fork | 127×255 / 64 | 1 | 31.531 / 22.768 | 27.79% | 3 / 3 | 165620 / 165620 | 508 / 1276 |
| fork | 127×255 / 64 | 8 | 32.684 / 24.699 | 24.43% | 3 / 3 | 178108 / 178108 | 4064 / 10208 |
| fork | 127×255 / 64 | 64 | 57.134 / 54.553 | 4.52% | 5 / 5 | 326908 / 326908 | 32512 / 81664 |
| fork | 127×255 / 64 | 512 | 144.435 / 122.815 | 14.97% | 5 / 5 | 1468412 / 1468412 | 260096 / 653312 |
| fork | 127×255 / 64 | 4096 | 763.937 / 710.507 | 6.99% | 5 / 5 | 10600444 / 10600444 | 2080768 / 5226496 |
| fork | 512×512 / 64 | 1 | 31.407 / 24.178 | 23.02% | 3 / 3 | 1188352 / 1188352 | 2048 / 2304 |
| fork | 512×512 / 64 | 8 | 35.193 / 30.164 | 14.29% | 3 / 3 | 1218816 / 1218816 | 16384 / 18432 |
| fork | 512×512 / 64 | 64 | 81.115 / 79.941 | 1.45% | 5 / 5 | 1577216 / 1577216 | 131072 / 147456 |
| fork | 512×512 / 64 | 512 | 319.111 / 259.431 | 18.70% | 5 / 5 | 4329728 / 4329728 | 1048576 / 1179648 |
| fork | 512×512 / 64 | 4096 | 1721.625 / 1639.502 | 4.77% | 5 / 5 | 26349824 / 26349824 | 8388608 / 9437184 |
| join | 64×64 / 64 | 1 | 25.699 / 23.276 | 9.43% | 6 / 6 | 34304 / 34304 | 256 / 256 |
| join | 64×64 / 64 | 8 | 33.439 / 23.557 | 29.55% | 6 / 6 | 39680 / 39680 | 2048 / 2048 |
| join | 64×64 / 64 | 64 | 45.607 / 38.526 | 15.53% | 6 / 7 | 82688 / 82688 | 16384 / 16384 |
| join | 64×64 / 64 | 512 | 65.537 / 64.660 | 1.34% | 6 / 6 | 426752 / 426752 | 131072 / 131072 |
| join | 64×64 / 64 | 4096 | 273.846 / 223.361 | 18.44% | 6 / 6 | 3179264 / 3179264 | 1048576 / 1048576 |
| join | 128×512 / 512 | 1 | 34.513 / 27.831 | 19.36% | 6 / 6 | 535040 / 535040 | 512 / 2048 |
| join | 128×512 / 512 | 8 | 37.341 / 32.080 | 14.09% | 6 / 6 | 578048 / 578048 | 4096 / 16384 |
| join | 128×512 / 512 | 64 | 68.066 / 63.647 | 6.49% | 8 / 8 | 922112 / 922112 | 32768 / 131072 |
| join | 128×512 / 512 | 512 | 246.949 / 180.629 | 26.86% | 8 / 8 | 3674624 / 3674624 | 262144 / 1048576 |
| join | 128×512 / 512 | 4096 | 1094.208 / 1016.388 | 7.11% | 8 / 7 | 25694720 / 25694720 | 2097152 / 8388608 |
| join | 512×128 / 128 | 1 | 33.958 / 26.004 | 23.42% | 6 / 6 | 531456 / 531456 | 2048 / 512 |
| join | 512×128 / 128 | 8 | 35.668 / 27.707 | 22.32% | 6 / 6 | 560128 / 560128 | 16384 / 4096 |
| join | 512×128 / 128 | 64 | 72.057 / 65.658 | 8.88% | 8 / 8 | 789504 / 789504 | 131072 / 32768 |
| join | 512×128 / 128 | 512 | 179.660 / 166.050 | 7.58% | 8 / 8 | 2624512 / 2624512 | 1048576 / 262144 |
| join | 512×128 / 128 | 4096 | 860.214 / 860.572 | -0.04% | 8 / 8 | 17304576 / 17304576 | 8388608 / 2097152 |
| join | 127×255 / 255 | 1 | 34.219 / 26.714 | 21.93% | 6 / 6 | 264688 / 264688 | 508 / 1020 |
| join | 127×255 / 255 | 8 | 36.136 / 28.938 | 19.92% | 6 / 6 | 286108 / 286108 | 4064 / 8160 |
| join | 127×255 / 255 | 64 | 55.485 / 51.709 | 6.81% | 8 / 8 | 457468 / 457468 | 32512 / 65280 |
| join | 127×255 / 255 | 512 | 153.574 / 120.285 | 21.68% | 8 / 8 | 1828348 / 1828348 | 260096 / 522240 |
| join | 127×255 / 255 | 4096 | 658.741 / 620.959 | 5.74% | 8 / 7 | 12795388 / 12795388 | 2080768 / 4177920 |
| join | 512×512 / 512 | 1 | 33.577 / 29.393 | 12.46% | 6 / 6 | 2109440 / 2109440 | 2048 / 2048 |
| join | 512×512 / 512 | 8 | 45.300 / 36.804 | 18.75% | 6 / 6 | 2152448 / 2152448 | 16384 / 16384 |
| join | 512×512 / 512 | 64 | 81.169 / 80.592 | 0.71% | 8 / 8 | 2496512 / 2496512 | 131072 / 131072 |
| join | 512×512 / 512 | 512 | 317.778 / 263.564 | 17.06% | 8 / 8 | 5249024 / 5249024 | 1048576 / 1048576 |
| join | 512×512 / 512 | 4096 | 1645.683 / 1637.286 | 0.51% | 8 / 8 | 27269120 / 27269120 | 8388608 / 8388608 |

### Placement cases against #111

| Graph | Shape | Rows | µs #111 / #119 | Saved | Launches | Peak bytes | Plan |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| map | 3x17 | 1 | 1.334 / 1.412 | -5.85% | 0 / 0 | 68 / 68 | Cpu |
| map | 3x17 | 8 | 1.941 / 2.044 | -5.31% | 0 / 0 | 68 / 68 | Cpu |
| map | 3x17 | 64 | 5.347 / 5.459 | -2.09% | 0 / 0 | 68 / 68 | Cpu |
| map | 3x17 | 512 | 31.937 / 32.194 | -0.80% | 0 / 0 | 68 / 68 | Cpu |
| map | 3x17 | 4096 | 200.830 / 161.452 | 19.61% | 1 / 1 | 1671236 / 1671236 | Fused |
| sum | 3x17 | 1 | 1.243 / 1.347 | -8.37% | 0 / 0 | 68 / 68 | Cpu |
| sum | 3x17 | 8 | 1.762 / 1.881 | -6.75% | 0 / 0 | 68 / 68 | Cpu |
| sum | 3x17 | 64 | 4.626 / 4.734 | -2.33% | 0 / 0 | 68 / 68 | Cpu |
| sum | 3x17 | 512 | 26.646 / 26.778 | -0.50% | 0 / 0 | 68 / 68 | Cpu |
| sum | 3x17 | 4096 | 92.885 / 93.410 | -0.57% | 1 / 1 | 884804 / 884804 | Fused |
| map | 1024 | 1 | 1.777 / 1.836 | -3.32% | 0 / 0 | 4096 / 4096 | Cpu |
| map | 1024 | 8 | 4.968 / 5.037 | -1.39% | 0 / 0 | 4096 / 4096 | Cpu |
| map | 1024 | 64 | 29.944 / 29.308 | 2.12% | 0 / 0 | 4096 / 4096 | Cpu |
| map | 1024 | 512 | 372.364 / 371.610 | 0.20% | 1 / 1 | 4198400 / 4198400 | Fused |
| map | 1024 | 4096 | 2504.340 / 2494.756 | 0.38% | 1 / 1 | 33558528 / 33558528 | Fused |
| sum | 1024 | 1 | 1.648 / 1.515 | 8.07% | 0 / 0 | 4096 / 4096 | Cpu |
| sum | 1024 | 8 | 2.903 / 3.003 | -3.44% | 0 / 0 | 4096 / 4096 | Cpu |
| sum | 1024 | 64 | 13.846 / 13.800 | 0.33% | 0 / 0 | 4096 / 4096 | Cpu |
| sum | 1024 | 512 | 151.781 / 148.768 | 1.99% | 0 / 0 | 4096 / 4096 | Cpu |
| sum | 1024 | 4096 | 1098.637 / 1087.768 | 0.99% | 1 / 1 | 16797696 / 16797696 | Fused |
| map | 8x128 | 1 | 1.797 / 1.872 | -4.17% | 0 / 0 | 512 / 512 | Cpu |
| map | 8x128 | 8 | 5.039 / 5.158 | -2.36% | 0 / 0 | 512 / 512 | Cpu |
| map | 8x128 | 64 | 31.135 / 30.985 | 0.48% | 0 / 0 | 512 / 512 | Cpu |
| map | 8x128 | 512 | 281.781 / 282.406 | -0.22% | 0 / 0 | 512 / 512 | Cpu |
| map | 8x128 | 4096 | 2520.947 / 2496.647 | 0.96% | 1 / 1 | 33554944 / 33554944 | Fused |
| sum | 8x128 | 1 | 1.685 / 1.525 | 9.50% | 0 / 0 | 512 / 512 | Cpu |
| sum | 8x128 | 8 | 2.970 / 3.600 | -21.21% | 0 / 0 | 512 / 512 | Cpu |
| sum | 8x128 | 64 | 14.823 / 15.194 | -2.50% | 0 / 0 | 512 / 512 | Cpu |
| sum | 8x128 | 512 | 184.391 / 152.978 | 17.04% | 0 / 0 | 512 / 512 | Cpu |
| sum | 8x128 | 4096 | 1133.179 / 1126.021 | 0.63% | 1 / 1 | 16908800 / 16908800 | Fused |
| sigmoid | 64x64 | 1 | 2.434 / 2.342 | 3.78% | 0 / 0 | 16640 / 16640 | Cpu |
| sigmoid | 64x64 | 8 | 3.530 / 3.947 | -11.81% | 0 / 0 | 16640 / 16640 | Cpu |
| sigmoid | 64x64 | 64 | 11.241 / 11.538 | -2.64% | 0 / 0 | 16640 / 16640 | Cpu |
| sigmoid | 64x64 | 512 | 45.482 / 47.048 | -3.44% | 1 / 1 | 278784 / 278784 | Fused |
| sigmoid | 64x64 | 4096 | 242.931 / 195.954 | 19.34% | 1 / 1 | 2113792 / 2113792 | Fused |
| silu | 64x64 | 1 | 3.022 / 3.233 | -6.98% | 0 / 0 | 16640 / 16640 | Cpu |
| silu | 64x64 | 8 | 4.231 / 4.372 | -3.33% | 0 / 0 | 16640 / 16640 | Cpu |
| silu | 64x64 | 64 | 12.444 / 12.694 | -2.01% | 0 / 0 | 16640 / 16640 | Cpu |
| silu | 64x64 | 512 | 45.092 / 46.662 | -3.48% | 1 / 1 | 278784 / 278784 | Fused |
| silu | 64x64 | 4096 | 244.227 / 197.167 | 19.27% | 1 / 1 | 2113792 / 2113792 | Fused |
| sigmoid | 128x512 | 1 | 5.469 / 5.022 | 8.17% | 0 / 0 | 264192 / 264192 | Cpu |
| sigmoid | 128x512 | 8 | 20.254 / 20.123 | 0.65% | 0 / 0 | 264192 / 264192 | Cpu |
| sigmoid | 128x512 | 64 | 47.677 / 42.385 | 11.10% | 2 / 2 | 526336 / 526336 | Separate |
| sigmoid | 128x512 | 512 | 196.571 / 143.501 | 27.00% | 1 / 1 | 1574912 / 1574912 | Fused |
| sigmoid | 128x512 | 4096 | 932.336 / 933.391 | -0.11% | 1 / 1 | 10749952 / 10749952 | Fused |
| silu | 128x512 | 1 | 5.112 / 5.248 | -2.66% | 0 / 0 | 264192 / 264192 | Cpu |
| silu | 128x512 | 8 | 20.897 / 21.013 | -0.56% | 0 / 0 | 264192 / 264192 | Cpu |
| silu | 128x512 | 64 | 44.501 / 42.238 | 5.09% | 2 / 2 | 526336 / 526336 | Separate |
| silu | 128x512 | 512 | 212.431 / 143.470 | 32.46% | 1 / 1 | 1574912 / 1574912 | Fused |
| silu | 128x512 | 4096 | 933.449 / 934.547 | -0.12% | 1 / 1 | 10749952 / 10749952 | Fused |
| sigmoid | 512x128 | 1 | 4.248 / 4.429 | -4.26% | 0 / 0 | 262656 / 262656 | Cpu |
| sigmoid | 512x128 | 8 | 19.978 / 19.476 | 2.51% | 0 / 0 | 262656 / 262656 | Cpu |
| sigmoid | 512x128 | 64 | 49.728 / 44.108 | 11.30% | 2 / 2 | 426496 / 426496 | Separate |
| sigmoid | 512x128 | 512 | 159.624 / 145.516 | 8.84% | 2 / 2 | 1573376 / 1573376 | Separate |
| sigmoid | 512x128 | 4096 | 823.064 / 813.992 | 1.10% | 2 / 2 | 10748416 / 10748416 | Separate |
| silu | 512x128 | 1 | 4.489 / 5.765 | -28.43% | 0 / 0 | 262656 / 262656 | Cpu |
| silu | 512x128 | 8 | 19.971 / 20.003 | -0.16% | 0 / 0 | 262656 / 262656 | Cpu |
| silu | 512x128 | 64 | 50.111 / 45.404 | 9.39% | 2 / 2 | 426496 / 426496 | Separate |
| silu | 512x128 | 512 | 160.051 / 145.778 | 8.92% | 2 / 2 | 1573376 / 1573376 | Separate |
| silu | 512x128 | 4096 | 816.921 / 813.325 | 0.44% | 2 / 2 | 10748416 / 10748416 | Separate |
| sigmoid | 512x512 | 1 | 10.280 / 10.431 | -1.47% | 0 / 0 | 1050624 / 1050624 | Cpu |
| sigmoid | 512x512 | 8 | 25.867 / 20.118 | 22.23% | 1 / 1 | 1083392 / 1083392 | Fused |
| sigmoid | 512x512 | 64 | 60.465 / 59.142 | 2.19% | 2 / 2 | 1312768 / 1312768 | Separate |
| sigmoid | 512x512 | 512 | 274.321 / 226.854 | 17.30% | 2 / 2 | 3147776 / 3147776 | Separate |
| sigmoid | 512x512 | 4096 | 1451.634 / 1434.040 | 1.21% | 2 / 2 | 17827840 / 17827840 | Separate |
| silu | 512x512 | 1 | 10.501 / 11.284 | -7.46% | 0 / 0 | 1050624 / 1050624 | Cpu |
| silu | 512x512 | 8 | 26.266 / 20.342 | 22.55% | 1 / 1 | 1083392 / 1083392 | Fused |
| silu | 512x512 | 64 | 60.777 / 59.392 | 2.28% | 2 / 2 | 1312768 / 1312768 | Separate |
| silu | 512x512 | 512 | 273.629 / 227.318 | 16.92% | 2 / 2 | 3147776 / 3147776 | Separate |
| silu | 512x512 | 4096 | 1466.635 / 1441.093 | 1.74% | 2 / 2 | 17827840 / 17827840 | Separate |
| sigmoid | 127x255 | 1 | 3.599 / 3.762 | -4.53% | 0 / 0 | 130560 / 130560 | Cpu |
| sigmoid | 127x255 | 8 | 12.658 / 12.762 | -0.82% | 0 / 0 | 130560 / 130560 | Cpu |
| sigmoid | 127x255 | 64 | 39.283 / 31.917 | 18.75% | 2 / 2 | 261120 / 261120 | Separate |
| sigmoid | 127x255 | 512 | 143.980 / 99.232 | 31.08% | 2 / 2 | 1175040 / 1175040 | Separate |
| sigmoid | 127x255 | 4096 | 575.567 / 571.218 | 0.76% | 1 / 1 | 6389248 / 6389248 | Fused |
| silu | 127x255 | 1 | 4.783 / 4.931 | -3.09% | 0 / 0 | 130560 / 130560 | Cpu |
| silu | 127x255 | 8 | 12.987 / 13.210 | -1.72% | 0 / 0 | 130560 / 130560 | Cpu |
| silu | 127x255 | 64 | 36.969 / 33.213 | 10.16% | 2 / 2 | 261120 / 261120 | Separate |
| silu | 127x255 | 512 | 143.074 / 98.839 | 30.92% | 2 / 2 | 1175040 / 1175040 | Separate |
| silu | 127x255 | 4096 | 574.129 / 570.201 | 0.68% | 1 / 1 | 6389248 / 6389248 | Fused |

### Revised branch cases against #117 and #118

| Graph | K×N / M | Rows | µs #117 / #118 / #119 | Saved vs #117 / #118 | Launches | H2D / D2H bytes | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 64×64 / 64 | 1 | 21.339 / 21.524 / 21.526 | -0.88% / -0.01% | 3 | 256 / 512 | 34304 |
| fork | 64×64 / 64 | 8 | 22.065 / 21.985 / 22.178 | -0.51% / -0.88% | 3 | 2048 / 4096 | 39680 |
| fork | 64×64 / 64 | 64 | 40.291 / 40.195 / 39.961 | 0.82% / 0.58% | 4 | 16384 / 32768 | 82688 |
| fork | 64×64 / 64 | 512 | 78.207 / 75.310 / 75.047 | 4.04% / 0.35% | 3 | 131072 / 262144 | 426752 |
| fork | 64×64 / 64 | 4096 | 343.133 / 342.451 / 290.414 | 15.36% / 15.20% | 3 | 1048576 / 2097152 | 3179264 |
| fork | 128×512 / 64 | 1 | 22.239 / 22.339 / 22.398 | -0.71% / -0.26% | 3 | 512 / 2304 | 300544 |
| fork | 128×512 / 64 | 8 | 26.462 / 25.962 / 26.636 | -0.66% / -2.60% | 3 | 4096 / 18432 | 320256 |
| fork | 128×512 / 64 | 64 | 57.750 / 57.360 / 50.176 | 13.12% / 12.52% | 5 | 32768 / 147456 | 592640 |
| fork | 128×512 / 64 | 512 | 193.185 / 196.318 / 164.948 | 14.62% / 15.98% | 4 | 262144 / 1179648 | 1739520 |
| fork | 128×512 / 64 | 4096 | 1120.298 / 1116.559 / 1079.380 | 3.65% / 3.33% | 5 | 2097152 / 9437184 | 19172096 |
| fork | 512×128 / 64 | 1 | 23.742 / 23.775 / 23.816 | -0.31% / -0.17% | 3 | 2048 / 768 | 400128 |
| fork | 512×128 / 64 | 8 | 25.597 / 25.519 / 25.596 | 0.00% / -0.30% | 3 | 16384 / 6144 | 428800 |
| fork | 512×128 / 64 | 64 | 62.880 / 64.661 / 64.847 | -3.13% / -0.29% | 5 | 131072 / 49152 | 658176 |
| fork | 512×128 / 64 | 512 | 175.878 / 178.154 / 175.634 | 0.14% / 1.41% | 5 | 1048576 / 393216 | 2493184 |
| fork | 512×128 / 64 | 4096 | 959.943 / 957.017 / 927.502 | 3.38% / 3.08% | 5 | 8388608 / 3145728 | 17173248 |
| fork | 127×255 / 64 | 1 | 22.861 / 22.958 / 22.768 | 0.41% / 0.83% | 3 | 508 / 1276 | 165620 |
| fork | 127×255 / 64 | 8 | 24.774 / 24.939 / 24.699 | 0.30% / 0.96% | 3 | 4064 / 10208 | 178108 |
| fork | 127×255 / 64 | 64 | 54.232 / 54.201 / 54.553 | -0.59% / -0.65% | 5 | 32512 / 81664 | 326908 |
| fork | 127×255 / 64 | 512 | 121.919 / 124.505 / 122.815 | -0.73% / 1.36% | 5 | 260096 / 653312 | 1468412 |
| fork | 127×255 / 64 | 4096 | 742.502 / 747.275 / 710.507 | 4.31% / 4.92% | 5 | 2080768 / 5226496 | 10600444 |
| fork | 512×512 / 64 | 1 | 23.867 / 24.068 / 24.178 | -1.30% / -0.46% | 3 | 2048 / 2304 | 1188352 |
| fork | 512×512 / 64 | 8 | 29.363 / 29.305 / 30.164 | -2.73% / -2.93% | 3 | 16384 / 18432 | 1218816 |
| fork | 512×512 / 64 | 64 | 80.604 / 76.398 / 79.941 | 0.82% / -4.64% | 5 | 131072 / 147456 | 1577216 |
| fork | 512×512 / 64 | 512 | 289.067 / 292.508 / 259.431 | 10.25% / 11.31% | 5 | 1048576 / 1179648 | 4329728 |
| fork | 512×512 / 64 | 4096 | 1671.257 / 1680.519 / 1639.502 | 1.90% / 2.44% | 5 | 8388608 / 9437184 | 26349824 |
| join | 64×64 / 64 | 1 | 23.491 / 23.267 / 23.276 | 0.92% / -0.04% | 6 | 256 / 256 | 34304 |
| join | 64×64 / 64 | 8 | 24.064 / 23.864 / 23.557 | 2.11% / 1.29% | 6 | 2048 / 2048 | 39680 |
| join | 64×64 / 64 | 64 | 39.473 / 38.938 / 38.526 | 2.40% / 1.06% | 7 | 16384 / 16384 | 82688 |
| join | 64×64 / 64 | 512 | 64.961 / 64.485 / 64.660 | 0.46% / -0.27% | 6 | 131072 / 131072 | 426752 |
| join | 64×64 / 64 | 4096 | 250.857 / 255.597 / 223.361 | 10.96% / 12.61% | 6 | 1048576 / 1048576 | 3179264 |
| join | 128×512 / 512 | 1 | 27.707 / 27.758 / 27.831 | -0.45% / -0.26% | 6 | 512 / 2048 | 535040 |
| join | 128×512 / 512 | 8 | 32.446 / 31.946 / 32.080 | 1.13% / -0.42% | 6 | 4096 / 16384 | 578048 |
| join | 128×512 / 512 | 64 | 66.147 / 63.466 / 63.647 | 3.78% / -0.29% | 8 | 32768 / 131072 | 922112 |
| join | 128×512 / 512 | 512 | 208.720 / 214.931 / 180.629 | 13.46% / 15.96% | 8 | 262144 / 1048576 | 3674624 |
| join | 128×512 / 512 | 4096 | 978.827 / 979.447 / 1016.388 | -3.84% / -3.77% | 7 | 2097152 / 8388608 | 25694720 |
| join | 512×128 / 128 | 1 | 26.452 / 25.966 / 26.004 | 1.69% / -0.15% | 6 | 2048 / 512 | 531456 |
| join | 512×128 / 128 | 8 | 28.183 / 27.683 / 27.707 | 1.69% / -0.09% | 6 | 16384 / 4096 | 560128 |
| join | 512×128 / 128 | 64 | 70.502 / 64.270 / 65.658 | 6.87% / -2.16% | 8 | 131072 / 32768 | 789504 |
| join | 512×128 / 128 | 512 | 166.696 / 166.844 / 166.050 | 0.39% / 0.48% | 8 | 1048576 / 262144 | 2624512 |
| join | 512×128 / 128 | 4096 | 858.337 / 847.030 / 860.572 | -0.26% / -1.60% | 8 | 8388608 / 2097152 | 17304576 |
| join | 127×255 / 255 | 1 | 26.845 / 26.851 / 26.714 | 0.49% / 0.51% | 6 | 508 / 1020 | 264688 |
| join | 127×255 / 255 | 8 | 28.975 / 28.777 / 28.938 | 0.13% / -0.56% | 6 | 4064 / 8160 | 286108 |
| join | 127×255 / 255 | 64 | 51.173 / 52.274 / 51.709 | -1.05% / 1.08% | 8 | 32512 / 65280 | 457468 |
| join | 127×255 / 255 | 512 | 120.087 / 121.022 / 120.285 | -0.16% / 0.61% | 8 | 260096 / 522240 | 1828348 |
| join | 127×255 / 255 | 4096 | 611.420 / 611.490 / 620.959 | -1.56% / -1.55% | 7 | 2080768 / 4177920 | 12795388 |
| join | 512×512 / 512 | 1 | 29.213 / 29.432 / 29.393 | -0.62% / 0.13% | 6 | 2048 / 2048 | 2109440 |
| join | 512×512 / 512 | 8 | 36.705 / 36.899 / 36.804 | -0.27% / 0.26% | 6 | 16384 / 16384 | 2152448 |
| join | 512×512 / 512 | 64 | 80.054 / 78.524 / 80.592 | -0.67% / -2.63% | 8 | 131072 / 131072 | 2496512 |
| join | 512×512 / 512 | 512 | 293.228 / 293.776 / 263.564 | 10.12% / 10.28% | 8 | 1048576 / 1048576 | 5249024 |
| join | 512×512 / 512 | 4096 | 1640.356 / 1685.673 / 1637.286 | 0.19% / 2.87% | 8 | 8388608 / 8388608 | 27269120 |

## Independent CPU and GPU branches

On black (RTX 4070 Ti SUPER, CPU core 2), scheduling a ready GPU
product before an independent CPU product reduced warm execution time
in all 12 cases. The median saving was 7.47% and the range was
1.46–25.38%. These figures cover mixed graphs that declare the CPU
product first. Graphs already in a favorable order may see only
planning overhead.

The [example](../../tensor-engine-cuda/examples/branch_overlap.rs) keeps
the first weight on the host with `set_host_inputs([1])`. The second
weight stays cached on the GPU. Both calls use the same 128 MiB budget
and input data. Each product has shape [rows, K] × [K, N]. The fork
exports both results. The join uploads the CPU result and adds it to
the device result on the GPU. Only `set_branch_overlap` changes between
calls. Both modes use normal ordered submission. The scheduled mode
moves the GPU submission ahead of CPU computation.

Each of the [first](history/branch-overlap/branch1.csv.gz),
[second](history/branch-overlap/branch2.csv.gz) and
[third](history/branch-overlap/branch3.csv.gz) sweeps alternated
which mode went first. Drop four warmup pairs and take the median of
21 pairs per mode, then the median of the three sweep medians. Timings
include planning, transfers, execution and completion. Every output was
checked against CPU execution within 1e-5 times max(1, absolute reference).

The separate [Nsight Systems trace](history/branch-overlap/activity.csv)
covers one warm call per mode and case. Concurrent time estimates the
intersection of GPU GEMM with the host interval from releasing its input
to the next CUDA API call. This interval includes CPU computation in the
scheduled mode and a small amount of bookkeeping. It approximates overlap without a
direct CPU timer. It must not be subtracted from untraced timings.
Kernel sequences, bytes transferred and logical device peaks matched
between modes. There were no evictions.

| Graph | Rows | CPU K / GPU K / N | Graph / scheduled µs | Saved | Launches | H2D / D2H bytes | GPU peak bytes | Concurrent µs |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 8 | 32 / 1024 / 256 | 34.886 / 32.636 | 6.45% | 1 | 32768 / 8192 | 1089536 | 3.923 |
| fork | 64 | 32 / 1024 / 256 | 91.830 / 75.723 | 17.54% | 1 | 262144 / 65536 | 1376256 | 13.604 |
| fork | 256 | 32 / 1024 / 256 | 247.948 / 240.488 | 3.01% | 1 | 1048576 / 262144 | 2359296 | 11.160 |
| fork | 8 | 64 / 4096 / 1024 | 103.634 / 77.334 | 25.38% | 1 | 131072 / 32768 | 16941056 | 21.171 |
| fork | 64 | 64 / 4096 / 1024 | 344.358 / 297.005 | 13.75% | 1 | 1048576 / 262144 | 18087936 | 49.885 |
| fork | 256 | 64 / 4096 / 1024 | 1101.072 / 1007.655 | 8.48% | 1 | 4194304 / 1048576 | 22020096 | 93.887 |
| join | 8 | 32 / 1024 / 256 | 42.488 / 40.283 | 5.19% | 2 | 40960 / 8192 | 1089536 | 4.790 |
| join | 64 | 32 / 1024 / 256 | 95.845 / 89.648 | 6.47% | 2 | 327680 / 65536 | 1376256 | 12.556 |
| join | 256 | 32 / 1024 / 256 | 275.903 / 271.862 | 1.46% | 2 | 1310720 / 262144 | 2359296 | 11.432 |
| join | 8 | 64 / 4096 / 1024 | 108.311 / 85.509 | 21.05% | 2 | 163840 / 32768 | 16941056 | 22.751 |
| join | 64 | 64 / 4096 / 1024 | 367.609 / 322.683 | 12.22% | 2 | 1310720 / 262144 | 18087936 | 53.221 |
| join | 256 | 64 / 4096 / 1024 | 1155.004 / 1097.647 | 4.97% | 2 | 5242880 / 1048576 | 22020096 | 95.897 |

Run `python3 -B benchmarks/performance/branch_overlap.py` to verify the
archived comparison. To collect new data on black, run the following.

```bash
cargo build --locked --release -p tensor-engine-cuda --example branch_overlap
bin=target/release/examples/branch_overlap
out=$(mktemp -d)
for i in 1 2 3; do
    taskset -c 2 "$bin" > "$out/branch$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/branch" \
    taskset -c 2 "$bin" --trace > "$out/trace.log" 2>&1
python3 -B benchmarks/performance/branch_overlap.py "$out"
```

## Branch scheduling under memory pressure

On black (RTX 4070 Ti SUPER, driver 595.112.07), compare #120
(`060d616`) and #121 with branch overlap enabled in both. One independent
CPU product uses a 64×N matrix. Two GPU products share a keyed K×N weight.
Each GPU result reduces to one sum per row, then the two sums are added.
Graph order creates both matrices before reducing either. Under pressure
#121 can reduce the first before starting the second.

For R rows of Float32 data, let B = 4(KN + RK + RN) bytes, the working set
of one GPU product. Across eight shapes, median time savings were

- **20.32% at B**. Spilling and reloading R values replaced RN values.
  At K=N=256 the shared weight also stayed cached across calls.
- **27.54% at B + 4R**. Evictions fell from one to zero in every case.
  At K=2048 the peak increased by 4R bytes to avoid the spill.
- **4.38% at B + 4RN**. Neither version evicted data. The smaller live
  set saved 4R(N−1) bytes. The smallest case took 0.99% longer.
- **0.04% at 128 MiB**. Both used the full-capacity scheduling path.
  Changes ranged from 1.54% slower to 0.89% faster.

Each cell shows #120 / #121 or a single unchanged value. Saved is the
decrease in elapsed time. Times include scheduling, execution, transfers
and completion. Each is the median of six process medians, with four
warmups and 21 timed calls per case per process. Launch order alternated
by round. Both outputs matched the CPU reference exactly for these inputs.
A backend wrapper counted actual host/device payloads without turning on
synchronous profiling. Evictions include clean discards. Peak is runtime
device accounting including workspace and cached weights, excluding driver
and allocator pools. These timings combine changes to overlap and traffic.

| K×N | Rows | Budget B | Time µs | Saved | H2D B | D2H B | Evictions | Peak B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 16 | 294912 | 77.894 / 53.759 | 30.98% | 311296 / 32832 | 16448 / 128 | 2 / 1 | 294912 |
| 256×256 | 16 | 294976 | 55.849 / 41.708 | 25.32% | 49152 / 32768 | 16448 / 64 | 1 / 0 | 294976 |
| 256×256 | 16 | 311296 | 41.303 / 41.712 | -0.99% | 32768 | 64 | 0 | 311296 / 294976 |
| 256×256 | 16 | 134217728 | 37.285 / 37.859 | -1.54% | 32768 | 64 | 0 | 311296 |
| 256×256 | 64 | 393216 | 112.942 / 82.203 | 27.22% | 458752 / 131328 | 65792 / 512 | 2 / 1 | 393216 |
| 256×256 | 64 | 393472 | 92.761 / 62.865 | 32.23% | 196608 / 131072 | 65792 / 256 | 1 / 0 | 393472 |
| 256×256 | 64 | 458752 | 65.139 / 62.605 | 3.89% | 131072 | 256 | 0 | 458752 / 393472 |
| 256×256 | 64 | 134217728 | 59.322 / 59.252 | 0.12% | 131072 | 256 | 0 | 458752 |
| 256×256 | 256 | 786432 | 208.953 / 147.441 | 29.44% | 1048576 / 525312 | 263168 / 2048 | 2 / 1 | 786432 |
| 256×256 | 256 | 787456 | 185.464 / 126.063 | 32.03% | 786432 / 524288 | 263168 / 1024 | 1 / 0 | 787456 |
| 256×256 | 256 | 1048576 | 128.237 / 126.070 | 1.69% | 524288 | 1024 | 0 | 1048576 / 787456 |
| 256×256 | 256 | 134217728 | 122.203 / 123.228 | -0.84% | 524288 | 1024 | 0 | 1048576 |
| 256×256 | 512 | 1310720 | 347.795 / 240.639 | 30.81% | 1835008 / 1050624 | 526336 / 4096 | 2 / 1 | 1310720 |
| 256×256 | 512 | 1312768 | 323.026 / 216.865 | 32.86% | 1572864 / 1048576 | 526336 / 2048 | 1 / 0 | 1312768 |
| 256×256 | 512 | 1835008 | 219.646 / 217.433 | 1.01% | 1048576 | 2048 | 0 | 1835008 / 1312768 |
| 256×256 | 512 | 134217728 | 213.406 / 213.623 | -0.10% | 1048576 | 2048 | 0 | 1835008 |
| 2048×512 | 16 | 4358144 | 109.502 / 104.863 | 4.24% | 294912 / 262208 | 32832 / 128 | 1 | 4358144 |
| 2048×512 | 16 | 4358208 | 109.059 / 83.507 | 23.43% | 294912 / 262144 | 32832 / 64 | 1 / 0 | 4358144 / 4358208 |
| 2048×512 | 16 | 4390912 | 93.892 / 83.202 | 11.39% | 262144 | 64 | 0 | 4390912 / 4358208 |
| 2048×512 | 16 | 134217728 | 81.841 / 81.112 | 0.89% | 262144 | 64 | 0 | 4390912 |
| 2048×512 | 64 | 4849664 | 219.730 / 202.137 | 8.01% | 1179648 / 1048832 | 131328 / 512 | 1 | 4849664 |
| 2048×512 | 64 | 4849920 | 218.630 / 153.549 | 29.77% | 1179648 / 1048576 | 131328 / 256 | 1 / 0 | 4849664 / 4849920 |
| 2048×512 | 64 | 4980736 | 178.034 / 152.830 | 14.16% | 1048576 | 256 | 0 | 4980736 / 4849920 |
| 2048×512 | 64 | 134217728 | 150.571 / 150.632 | -0.04% | 1048576 | 256 | 0 | 4980736 |
| 2048×512 | 256 | 6815744 | 582.087 / 503.963 | 13.42% | 4718592 / 4195328 | 525312 / 2048 | 1 | 6815744 |
| 2048×512 | 256 | 6816768 | 581.271 / 439.798 | 24.34% | 4718592 / 4194304 | 525312 / 1024 | 1 / 0 | 6815744 / 6816768 |
| 2048×512 | 256 | 7340032 | 466.492 / 437.486 | 6.22% | 4194304 | 1024 | 0 | 7340032 / 6816768 |
| 2048×512 | 256 | 134217728 | 436.680 / 435.050 | 0.37% | 4194304 | 1024 | 0 | 7340032 |
| 2048×512 | 512 | 9437184 | 1048.766 / 909.346 | 13.29% | 9437184 / 8390656 | 1050624 / 4096 | 1 | 9437184 |
| 2048×512 | 512 | 9439232 | 1048.023 / 814.763 | 22.26% | 9437184 / 8388608 | 1050624 / 2048 | 1 / 0 | 9437184 / 9439232 |
| 2048×512 | 512 | 10485760 | 858.293 / 816.452 | 4.87% | 8388608 | 2048 | 0 | 10485760 / 9439232 |
| 2048×512 | 512 | 134217728 | 810.951 / 806.952 | 0.49% | 8388608 | 2048 | 0 | 10485760 |

Run `python3 benchmarks/performance/branch_pressure.py` to verify the
measurements in `history/branch-pressure/` including spill, reload
and matching weight bytes. To repeat, set `base` to a separate checkout
of `060d616` and run from the new checkout on black.

```bash
out=$(mktemp -d)
cp tensor-engine-cuda/examples/branch_pressure.rs "$base/tensor-engine-cuda/examples/"
for dir in "$base" .; do
    (cd "$dir" && cargo build --release --locked -p tensor-engine-cuda --example branch_pressure)
done
cp "$base/target/release/examples/branch_pressure" "$out/baseline"
cp target/release/examples/branch_pressure "$out/current"
for i in 1 2 3 4 5 6; do
    pair="baseline current"
    if [ $((i%2)) = 0 ]; then pair="current baseline"; fi
    for bin in $pair; do "$out/$bin" > "$out/$bin$i.csv"; done
done
python3 benchmarks/performance/branch_pressure.py "$out"
```

## Overlapping producer and consumer tiles

On black (RTX 4070 Ti SUPER, driver 595.112.07, i7-14700KF), multiply
16,385 rows of 512 Float32 elements by a keyed 512×512 matrix. The GPU
squares the result and doubles it twice. A host-only input is added to
both the original product and the final doubled value on the CPU.
This keeps the product live across the second branch.

Each pair compares the existing serial row loop with
[`set_tile_overlap(true)`](../../tensor-engine-runtime/docs/memory-management.md#overlapping-row-tiles)
in the same release binary. Both enable branch scheduling, start with an
empty session cache and verify identical outputs. Alternate the order,
discard two warmup pairs and report medians of eleven pairs. Timing covers
the entire streaming call including planning, worker startup and drain.
Peak counts logical device storage including workspace and cached weights.
Concurrent time measures wall time shared by the two stages, including
host work and transfers. It does not measure GPU utilization.

| MiB | Tiles | Median ms | Time change | Concurrent ms | Evictions | Spill MiB | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 129 / 65 | 20.390 / 13.963 | -31.52% | 9.601 | 0 / 64 | 0 / 32 | 1.75 / 2 |
| 4 | 43 / 22 | 18.340 / 17.119 | -6.66% | 9.954 | 0 / 21 | 0 / 31.5 | 3.25 / 4 |
| 8 | 19 / 10 | 20.968 / 15.852 | -24.40% | 9.801 | 0 / 9 | 0 / 31.5 | 6.25 / 8 |
| 16 | 9 / 5 | 18.679 / 20.250 | +8.41% | 10.743 | 0 / 4 | 0 / 30 | 12.25 / 16 |
| 32 | 5 / 5 | 18.399 / 18.376 | -0.13% | 0.000 | 0 / 0 | 0 / 0 | 24.25 / 24.25 |
| 64 | 3 / 3 | 19.983 / 19.978 | -0.02% | 0.000 | 0 / 0 | 0 / 0 | 48.25 / 48.25 |
| 128 | 2 / 2 | 17.962 / 17.929 | -0.18% | 0.000 | 0 / 0 | 0 / 0 | 96.25 / 96.25 |

Every call uploaded 34,605,056 bytes and downloaded 67,112,960 bytes.
A spill advanced the readback of the first product. No evicted value
needed a reload. The 2 MiB case saved 31.52% with twice as many rows per
full tile. At 16 MiB, 10.743 ms of concurrent work still left an 8.41%
regression. The timings combine wider tiles and concurrent execution, so
they do not isolate the contribution of each change. At 32–128 MiB the
candidate had fewer than three full tiles and used the serial path.
Small differences there reflect planning and run-to-run variation.

Verify [the saved trials](history/branch-tiles/black.csv) with
`python3 benchmarks/performance/branch_tiles.py`. To measure another CUDA host:

```sh
cargo run --release --locked -p tensor-engine-cuda --example branch_tiles > tiles.csv
python3 benchmarks/performance/branch_tiles.py tiles.csv
```

## Tiled products under a device budget

On black (RTX 4070 Ti SUPER), #122 compares the same session with
`set_matmul_tiling` disabled and enabled. For each Float32 product, the
first budget holds half the weight, the second holds the weight and half
the input and output rows, and the third fits the whole operation. The
first two budgets previously forced CPU execution. Both modes use a single
GPU product in the third case. These are logical budgets on a larger GPU.

All 12 constrained cases improved. When the weight itself exceeded the
budget, speedups ranged from 1.63× to 4.55×. When a whole weight fit,
splitting rows gave 2.58× to 18.28×. The largest tight case uploaded
88 MiB including five passes over the 16 MiB input. At 20 MiB the same
product uploaded 24 MiB. Controls stayed within 0.4% of parity.

Times include planning, packing, transfers, kernels and host assembly.
Each time is the median of three process medians with nine alternating
pairs per process after two warmups. All 972 timed results matched CPU
exactly on these inputs. Peak and transfer columns describe the enabled
mode. The disabled mode used zero device bytes under pressure and the
same bytes in the full-budget control. Peak counts runtime-managed GPU
memory. Transfer totals use a separate profiled warmup with the final
export added for whole-device products. No weights were cached across calls.

| K×N | Rows | Budget MiB | Off / on ms | Speedup | Peak MiB | H2D MiB | D2H MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 64 | 2 | 1.001 / 0.614 | 1.630× | 1.9973 | 4.2500 | 0.2500 |
| 1024×1024 | 64 | 4.25 | 0.987 / 0.382 | 2.584× | 4.2500 | 4.2500 | 0.2500 |
| 1024×1024 | 64 | 4.5 | 0.358 / 0.357 | 1.003× | 4.5000 | 4.2500 | 0.2500 |
| 1024×1024 | 512 | 2 | 6.468 / 2.184 | 2.962× | 1.9961 | 16.0000 | 2.0000 |
| 1024×1024 | 512 | 6 | 6.467 / 0.712 | 9.083× | 6.0000 | 6.0000 | 2.0000 |
| 1024×1024 | 512 | 8 | 0.696 / 0.696 | 1.000× | 8.0000 | 6.0000 | 2.0000 |
| 1024×1024 | 2048 | 2 | 25.612 / 7.959 | 3.218× | 1.9961 | 52.0000 | 8.0000 |
| 1024×1024 | 2048 | 12 | 25.561 / 1.862 | 13.727× | 12.0000 | 12.0000 | 8.0000 |
| 1024×1024 | 2048 | 20 | 1.671 / 1.669 | 1.001× | 20.0000 | 12.0000 | 8.0000 |
| 2048×1024 | 64 | 4 | 1.981 / 1.117 | 1.773× | 3.9966 | 8.5000 | 0.2500 |
| 2048×1024 | 64 | 8.375 | 1.968 / 0.670 | 2.938× | 8.3750 | 8.5000 | 0.2500 |
| 2048×1024 | 64 | 8.75 | 0.634 / 0.635 | 0.997× | 8.7500 | 8.5000 | 0.2500 |
| 2048×1024 | 512 | 4 | 13.076 / 3.212 | 4.070× | 3.9951 | 28.0000 | 2.0000 |
| 2048×1024 | 512 | 11 | 13.111 / 1.150 | 11.401× | 11.0000 | 12.0000 | 2.0000 |
| 2048×1024 | 512 | 14 | 1.126 / 1.128 | 0.998× | 14.0000 | 12.0000 | 2.0000 |
| 2048×1024 | 2048 | 4 | 51.882 / 11.410 | 4.547× | 3.9951 | 88.0000 | 8.0000 |
| 2048×1024 | 2048 | 20 | 51.837 / 2.836 | 18.277× | 20.0000 | 24.0000 | 8.0000 |
| 2048×1024 | 2048 | 32 | 2.705 / 2.707 | 0.999× | 32.0000 | 24.0000 | 8.0000 |

Replay the archive in `history/tiled-matmul/` with
`python3 benchmarks/performance/tiled_matmul.py`. To collect new runs on Linux with CUDA:

```bash
cargo build --locked --release -p tensor-engine-cuda --example tiled_matmul
out=$(mktemp -d)
for i in 1 2 3; do
    target/release/examples/tiled_matmul > "$out/tiles$i.csv"
done
python3 benchmarks/performance/tiled_matmul.py "$out"
```

## Cost-based tile selection

Compare the stored #122 tiled runs with the calibrated planner on black
(RTX 4070 Ti SUPER). The same 18 Float32 workloads use the saved #81
MatMul and pageable transfer samples. The new run uses develop at
`1def552` plus the planner changes. #123–125 landed between measurements.
This historical comparison includes scheduler overhead and run-to-run
variation. It measures the combined impact of candidate selection and
reuse at traversal turns.

In all four cases that previously uploaded inputs repeatedly, time fell
15.81–24.72% and host-to-device bytes fell 34.26–48.08%. For 2048 rows,
K=2048 and a 4 MiB budget, uploads fell from 88 to 54 MiB. Across the other
14 cases transfer volumes were unchanged. The slowest relative change
was 1.78% at 64 rows and 2 MiB. Downloads always matched the output size.
Two cases used slightly more logical GPU memory within budget. Host
packing buffers and driver pools are excluded from the GPU peak.

Each pair shows #122 / calibrated, with unchanged counters printed once.
Saved is the reduction in time. Each time is the median of three process
medians, nine timed calls apiece after two warmups. The new runs omit the
old CPU timing loop and compute a CPU reference outside timing. All 486
timed results matched exactly. The first warmup records the bytes uploaded
and downloaded by the runtime, including the final export for full products.

| K×N | Rows | Budget MiB | Time ms | Saved | H2D MiB | D2H MiB | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 64 | 2 | 0.614 / 0.625 | -1.78% | 4.25 | 0.25 | 1.9973 |
| 1024×1024 | 64 | 4.25 | 0.382 / 0.382 | 0.12% | 4.25 | 0.25 | 4.25 |
| 1024×1024 | 64 | 4.5 | 0.357 / 0.358 | -0.26% | 4.25 | 0.25 | 4.5 |
| 1024×1024 | 512 | 2 | 2.184 / 1.644 | 24.72% | 16 / 9.3398 | 2 | 1.9961 / 1.835 |
| 1024×1024 | 512 | 6 | 0.712 / 0.706 | 0.80% | 6 | 2 | 6 |
| 1024×1024 | 512 | 8 | 0.696 / 0.697 | -0.05% | 6 | 2 | 8 |
| 1024×1024 | 2048 | 2 | 7.959 / 6.280 | 21.09% | 52 / 27 | 8 | 1.9961 / 1.9973 |
| 1024×1024 | 2048 | 12 | 1.862 / 1.821 | 2.21% | 12 | 8 | 12 |
| 1024×1024 | 2048 | 20 | 1.669 / 1.668 | 0.05% | 12 | 8 | 20 |
| 2048×1024 | 64 | 4 | 1.117 / 1.118 | -0.13% | 8.5 | 0.25 | 3.9966 |
| 2048×1024 | 64 | 8.375 | 0.670 / 0.680 | -1.53% | 8.5 | 0.25 | 8.375 |
| 2048×1024 | 64 | 8.75 | 0.635 / 0.643 | -1.15% | 8.5 | 0.25 | 8.75 |
| 2048×1024 | 512 | 4 | 3.212 / 2.704 | 15.81% | 28 / 18.4062 | 2 | 3.9951 / 3.8018 |
| 2048×1024 | 512 | 11 | 1.150 / 1.144 | 0.52% | 12 | 2 | 11 |
| 2048×1024 | 512 | 14 | 1.128 / 1.131 | -0.23% | 12 | 2 | 14 |
| 2048×1024 | 2048 | 4 | 11.410 / 9.601 | 15.86% | 88 / 54 | 8 | 3.9951 / 3.9966 |
| 2048×1024 | 2048 | 20 | 2.836 / 2.812 | 0.86% | 24 | 8 | 20 |
| 2048×1024 | 2048 | 32 | 2.707 / 2.721 | -0.53% | 24 | 8 | 32 |

Run `python3 benchmarks/performance/tile_cost.py` to check both archives.
To collect only the calibrated runs on black, use the following commands.

```bash
out=$(mktemp -d)
python3 benchmarks/performance/placement.py > "$out/costs.txt"
cargo build --locked --release -p tensor-engine-cuda --example tiled_matmul
for i in 1 2 3; do
    target/release/examples/tiled_matmul "$out/costs.txt" > "$out/tiles$i.csv"
done
python3 benchmarks/performance/tile_cost.py "$out"
```

## Overlapping tiled MatMul transfers

On black (RTX 4070 Ti SUPER, driver 595.112.07), compare the archived
#126 calibrated timings with the opt-in CUDA pipeline. The planner selects
the same tiles in both modes. CUDA splits the moving operand and result
into two slots inside that allocation and issues smaller kernels.
Host-to-device and device-to-host bytes and logical GPU peaks matched in
all 18 cases. Host staging is pinned and reused across calls. Cold setup,
driver pools and pinned host bytes are outside the reported GPU peaks.

- At half the weight size all six cases improved by 21.93–27.61%.
  Median kernel active time rose from 11.21% to 28.03% of the GPU
  activity window and median DMA overlap reached 46.61%.
- With space for the weight and half the rows, the median time saving was
  0.14%. Three cases slowed down, at worst by 2.67%. The fixed weight
  upload occurs before the pipeline starts. More kernels and staging
  can offset the gain from overlapping the remaining transfers.
- Full-budget controls use ordinary GPU execution in both modes. Their
  times changed by less than 0.6%.

Time pairs show #126 / pipeline. Each is the median of three process
medians with nine timed calls after two warmups. All 486 new outputs
matched CPU exactly. The original archive had no overlap traces. Separate
Nsight Systems captures used the synchronous and pipelined paths on the
same shapes with two warmups and two measured calls. Profiles do not
supply wall times in the table. The archive retains GPU event boundaries,
directions, payload sizes and stream IDs for both traces.

DMA overlap is the fraction of the union of H2D and D2H intervals that
intersects any kernel. Kernel active is the union of kernel intervals
divided by the span from first GPU activity to last completion per call.
This measures time coverage. It cannot establish SM occupancy or
arithmetic throughput. Both percentages show synchronous / pipeline
medians. The last column gives the pipeline time with both directions
of DMA and a kernel simultaneously active. Synchronous runs had none.

| K×N | Rows | Budget MiB | Time ms | Saved | H2D / D2H MiB | Peak MiB | DMA overlap % | Kernel active % | All three µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 64 | 2 | 0.625 / 0.457 | 26.94% | 4.2500 / 0.25 | 1.9973 | 0.00 / 22.90 | 7.78 / 19.26 | 21.76 |
| 1024×1024 | 64 | 4.25 | 0.382 / 0.373 | 2.23% | 4.2500 / 0.25 | 4.2500 | 0.00 / 8.09 | 7.32 / 10.33 | 1.10 |
| 1024×1024 | 64 | 4.5 | 0.358 / 0.358 | 0.01% | 4.2500 / 0.25 | 4.5000 | 0.00 / 0.00 | 4.68 / 4.73 | 0.00 |
| 1024×1024 | 512 | 2 | 1.644 / 1.190 | 27.59% | 9.3398 / 2 | 1.8350 | 0.00 / 58.01 | 11.41 / 27.89 | 124.62 |
| 1024×1024 | 512 | 6 | 0.706 / 0.723 | -2.44% | 6.0000 / 2 | 6.0000 | 0.00 / 12.58 | 7.99 / 9.97 | 23.23 |
| 1024×1024 | 512 | 8 | 0.697 / 0.694 | 0.40% | 6.0000 / 2 | 8.0000 | 0.00 / 0.00 | 8.88 / 8.84 | 0.00 |
| 1024×1024 | 2048 | 2 | 6.280 / 4.903 | 21.93% | 27.0000 / 8 | 1.9973 | 0.00 / 70.66 | 17.51 / 36.04 | 468.62 |
| 1024×1024 | 2048 | 12 | 1.821 / 1.856 | -1.95% | 12.0000 / 8 | 12.0000 | 0.00 / 15.90 | 10.11 / 11.94 | 91.60 |
| 1024×1024 | 2048 | 20 | 1.668 / 1.678 | -0.59% | 12.0000 / 8 | 20.0000 | 0.00 / 0.00 | 9.15 / 9.01 | 0.00 |
| 2048×1024 | 64 | 4 | 1.118 / 0.810 | 27.61% | 8.5000 / 0.25 | 3.9966 | 0.00 / 22.72 | 7.79 / 21.01 | 21.87 |
| 2048×1024 | 64 | 8.375 | 0.680 / 0.648 | 4.64% | 8.5000 / 0.25 | 8.3750 | 0.00 / 5.49 | 7.50 / 10.73 | 6.43 |
| 2048×1024 | 64 | 8.75 | 0.643 / 0.639 | 0.56% | 8.5000 / 0.25 | 8.7500 | 0.00 / 0.00 | 4.25 / 4.17 | 0.00 |
| 2048×1024 | 512 | 4 | 2.704 / 1.962 | 27.45% | 18.4062 / 2 | 3.8018 | 0.00 / 35.21 | 11.00 / 28.17 | 143.42 |
| 2048×1024 | 512 | 11 | 1.144 / 1.102 | 3.70% | 12.0000 / 2 | 11.0000 | 0.00 / 13.01 | 9.04 / 11.71 | 48.02 |
| 2048×1024 | 512 | 14 | 1.131 / 1.130 | 0.05% | 12.0000 / 2 | 14.0000 | 0.00 / 0.00 | 10.05 / 10.03 | 0.00 |
| 2048×1024 | 2048 | 4 | 9.601 / 7.424 | 22.67% | 54.0000 / 8 | 3.9966 | 0.00 / 61.11 | 13.76 / 35.16 | 663.18 |
| 2048×1024 | 2048 | 20 | 2.812 / 2.887 | -2.67% | 24.0000 / 8 | 20.0000 | 0.00 / 19.54 | 12.25 / 14.77 | 193.82 |
| 2048×1024 | 2048 | 32 | 2.721 / 2.715 | 0.22% | 24.0000 / 8 | 32.0000 | 0.00 / 0.00 | 10.74 / 10.69 | 0.00 |

Replay with `python3 -B benchmarks/performance/tile_pipeline.py`. To
capture new data on black without rerunning #126 wall timings, run

```bash
out=$(mktemp -d)
python3 benchmarks/performance/placement.py > "$out/costs.txt"
cargo build --locked --release -p tensor-engine-cuda --example tiled_matmul
bin=target/release/examples/tiled_matmul
for i in 1 2 3; do
    "$bin" "$out/costs.txt" --pipeline > "$out/tiles$i.csv"
done
for mode in sync pipe; do
    arg=""
    if [ "$mode" = pipe ]; then arg=--pipeline; fi
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
        -o "$out/$mode" "$bin" "$out/costs.txt" --trace $arg
done
python3 -B benchmarks/performance/tile_pipeline.py "$out"
```

## Sharing a tiled MatMul

On black (i7-14700KF and RTX 4070 Ti SUPER), compare the saved #127
pipeline with automatic CPU row sharing. The model selected 64 CPU rows
and 1984 GPU rows for both 2048-row products at half the weight size.
This was the best measured candidate in each case. The other ten tiled
cases stayed on the device, as did six controls that fit without tiling.

- At K=1024 and 2 MiB, elapsed time fell 18.12%. Kernel coverage dropped
  from 36.04% to 33.02% and transfer overlap rose from 70.66% to 76.88%.
  The logical GPU peak increased slightly within budget. Replanning the
  prefix also changes the tile geometry. The full gain cannot be attributed
  to the 3.125% of rows computed on the CPU alone.
- At K=2048 and 4 MiB, elapsed time fell 2.72%. Kernel coverage rose
  from 35.16% to 35.87%. Transfer overlap rose from 61.11% to 65.57%.
- The largest slowdown was 5.84% at 64 rows, K=1024 and 2 MiB. No worker
  started there. Transfers and peak matched. The three #127 process
  medians were 486, 455 and 457 µs vs 475, 485 and 483 µs. These historical
  runs do not isolate planning overhead from variation between runs.

Calibration combines #81 operator and copy costs, #122 CPU fallbacks and
#127 pipeline times. The median empty worker took 17,385 ns over 101 calls.
For each K×N, the model evaluated CPU blocks of 8 through 1024 rows in
powers of two using the upper quartile of 17 worker samples after two
warmups. Eleven proposed splits advanced to concurrent trials. Each got
nine samples after two warmups. The fastest upper quartile had to beat
both standalone medians. Calibration samples are separate from final
timings. These results describe the calibrated shapes on this host.

Pairs show #127 / new except the CPU / GPU row counts. Single byte
counters are unchanged. Times include dispatch, threads, transfers and
completion. All 486 timed outputs matched CPU exactly. Each time is the
median of three process medians with nine timed calls after two warmups.
The archived #127 trace and a new Nsight Systems trace provide kernel
active time and DMA overlap using the [same interval definitions](#overlapping-tiled-matmul-transfers).
Kernel active time covers the GPU activity window, excluding any remaining
CPU tail. It does not measure SM occupancy. Peak is logical device memory.

| K×N | M | Budget MiB | CPU / GPU rows | Time ms | Saved | H2D MiB | D2H MiB | Peak MiB | Kernel active % | DMA overlap % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 64 | 2 | 0 / 64 | 0.457 / 0.483 | -5.84% | 4.25 | 0.25 | 1.9973 | 19.26 / 19.90 | 22.90 / 23.47 |
| 1024×1024 | 64 | 4.25 | 0 / 64 | 0.373 / 0.377 | -1.07% | 4.25 | 0.25 | 4.25 | 10.33 / 10.45 | 8.09 / 7.93 |
| 1024×1024 | 64 | 4.5 | 0 / 64 | 0.358 / 0.360 | -0.60% | 4.25 | 0.25 | 4.5 | 4.73 / 4.82 | 0.00 / 0.00 |
| 1024×1024 | 512 | 2 | 0 / 512 | 1.190 / 1.197 | -0.58% | 9.3398 | 2 | 1.835 | 27.89 / 28.06 | 58.01 / 58.67 |
| 1024×1024 | 512 | 6 | 0 / 512 | 0.723 / 0.733 | -1.36% | 6 | 2 | 6 | 9.97 / 10.33 | 12.58 / 13.15 |
| 1024×1024 | 512 | 8 | 0 / 512 | 0.694 / 0.705 | -1.67% | 6 | 2 | 8 | 8.84 / 8.88 | 0.00 / 0.00 |
| 1024×1024 | 2048 | 2 | 64 / 1984 | 4.903 / 4.015 | 18.12% | 27 / 26.2812 | 8 / 7.75 | 1.9973 / 1.9996 | 36.04 / 33.02 | 70.66 / 76.88 |
| 1024×1024 | 2048 | 12 | 0 / 2048 | 1.856 / 1.829 | 1.48% | 12 | 8 | 12 | 11.94 / 12.07 | 15.90 / 16.41 |
| 1024×1024 | 2048 | 20 | 0 / 2048 | 1.678 / 1.682 | -0.25% | 12 | 8 | 20 | 9.01 / 8.97 | 0.00 / 0.00 |
| 2048×1024 | 64 | 4 | 0 / 64 | 0.810 / 0.802 | 1.00% | 8.5 | 0.25 | 3.9966 | 21.01 / 20.54 | 22.72 / 22.75 |
| 2048×1024 | 64 | 8.375 | 0 / 64 | 0.648 / 0.649 | -0.04% | 8.5 | 0.25 | 8.375 | 10.73 / 10.81 | 5.49 / 5.48 |
| 2048×1024 | 64 | 8.75 | 0 / 64 | 0.639 / 0.643 | -0.68% | 8.5 | 0.25 | 8.75 | 4.17 / 4.28 | 0.00 / 0.00 |
| 2048×1024 | 512 | 4 | 0 / 512 | 1.962 / 1.961 | 0.03% | 18.4062 | 2 | 3.8018 | 28.17 / 26.16 | 35.21 / 35.35 |
| 2048×1024 | 512 | 11 | 0 / 512 | 1.102 / 1.106 | -0.39% | 12 | 2 | 11 | 11.71 / 11.49 | 13.01 / 12.78 |
| 2048×1024 | 512 | 14 | 0 / 512 | 1.130 / 1.133 | -0.22% | 12 | 2 | 14 | 10.03 / 9.99 | 0.00 / 0.00 |
| 2048×1024 | 2048 | 4 | 64 / 1984 | 7.424 / 7.222 | 2.72% | 54 / 52.5625 | 8 / 7.75 | 3.9966 / 3.993 | 35.16 / 35.87 | 61.11 / 65.57 |
| 2048×1024 | 2048 | 20 | 0 / 2048 | 2.887 / 2.885 | 0.04% | 24 | 8 | 20 | 14.77 / 14.89 | 19.54 / 19.94 |
| 2048×1024 | 2048 | 32 | 0 / 2048 | 2.715 / 2.715 | -0.00% | 24 | 8 | 32 | 10.69 / 10.74 | 0.00 / 0.00 |

Replay the archived comparison with
`python3 -B benchmarks/performance/shared_matmul.py`. The worker and
candidate measurements live alongside the final timings and GPU events
in `history/shared-matmul/`. To calibrate and measure on black, run

```bash
out=$(mktemp -d)
cargo build --locked --release -p tensor-engine-cuda --example worker_cost --example tiled_matmul
worker=target/release/examples/worker_cost
bin=target/release/examples/tiled_matmul
"$worker" --launch > "$out/worker.txt"
"$worker" > "$out/worker.csv"
python3 -B benchmarks/performance/share_calibration.py "$out" > "$out/initial.txt"
for r in 8 16 32 64 128 256 512 1024; do
    "$bin" "$out/initial.txt" --pipeline --probe="$r" > "$out/probe$r.csv"
done
python3 -B benchmarks/performance/share_calibration.py "$out" > "$out/share.txt"
for i in 1 2 3; do
    "$bin" "$out/share.txt" --pipeline > "$out/tiles$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/shared" "$bin" "$out/share.txt" --pipeline --trace
python3 -B benchmarks/performance/shared_matmul.py "$out"
```

## Reusing the CPU worker and packed weights

On black, the median empty dispatch and wait fell from 17.385 µs in
#128 to 2.594 µs with a persistent worker (101 samples). For 256 CPU
rows, median calibration times fell from 6.043 to 3.191 ms at K=1024
and from 9.665 to 6.290 ms at K=2048. These include a change from graph
execution to a direct CPU kernel with warm panels. They do not isolate
packing alone.

The two tightest 2048-row cases moved from 3.125% to 12.5% CPU.
At 2 MiB this saved 4.33% wall time. At 4 MiB transfers fell but kernel
coverage and DMA overlap also fell, and wall time rose 0.28%. The first
profiled calls took 12.364 and 10.200 ms respectively, including setup.
Each session started one thread and packed once with ten subsequent hits.
Two looser budgets chose eight CPU rows (0.39%) without packing. The
other 14 cases started no worker, including the largest slowdown (4.39%).
Historical timings include run-to-run variation.

Pairs show saved #128 / new results. Single transfer and GPU peak values
are unchanged. Packed MiB is the new peak capacity of retained CPU panels.
The logical GPU peak excludes driver allocations. Neither peak includes
host staging, stacks or transient CPU allocations. Kernel active measures
the fraction of the first-to-last GPU event interval covered by kernels,
not SM occupancy. DMA overlap measures the fraction of copy time covered
by kernels. Both use the last two of four calls in a separate Nsight
Systems trace. CPU rows divided by M gives the CPU share.

| K×N | M | Budget MiB | CPU rows | Time ms | Saved | H2D MiB | D2H MiB | GPU peak MiB | Packed MiB | Kernel active % | DMA overlap % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 64 | 2 | 0 / 0 | 0.483 / 0.461 | 4.74% | 4.25 | 0.25 | 1.9973 | 0 | 19.90 / 19.56 | 23.47 / 22.31 |
| 1024×1024 | 64 | 4.25 | 0 / 0 | 0.377 / 0.374 | 0.74% | 4.25 | 0.25 | 4.25 | 0 | 10.45 / 10.36 | 7.93 / 8.06 |
| 1024×1024 | 64 | 4.5 | 0 / 0 | 0.360 / 0.360 | -0.15% | 4.25 | 0.25 | 4.5 | 0 | 4.82 / 4.72 | 0.00 / 0.00 |
| 1024×1024 | 512 | 2 | 0 / 0 | 1.197 / 1.197 | -0.02% | 9.3398 | 2 | 1.835 | 0 | 28.06 / 28.40 | 58.67 / 57.65 |
| 1024×1024 | 512 | 6 | 0 / 0 | 0.733 / 0.729 | 0.55% | 6 | 2 | 6 | 0 | 10.33 / 10.01 | 13.15 / 12.55 |
| 1024×1024 | 512 | 8 | 0 / 0 | 0.705 / 0.697 | 1.24% | 6 | 2 | 8 | 0 | 8.88 / 8.77 | 0.00 / 0.00 |
| 1024×1024 | 2048 | 2 | 64 / 256 | 4.015 / 3.841 | 4.33% | 26.2812 / 24.125 | 7.75 / 7 | 1.9996 / 1.9976 | 4 | 33.02 / 33.78 | 76.88 / 74.98 |
| 1024×1024 | 2048 | 12 | 0 / 8 | 1.829 / 1.863 | -1.89% | 12 / 11.9688 | 8 / 7.9688 | 12 / 11.9688 | 0 | 12.07 / 12.13 | 16.41 / 15.98 |
| 1024×1024 | 2048 | 20 | 0 / 0 | 1.682 / 1.674 | 0.47% | 12 | 8 | 20 | 0 | 8.97 / 9.06 | 0.00 / 0.00 |
| 2048×1024 | 64 | 4 | 0 / 0 | 0.802 / 0.837 | -4.39% | 8.5 | 0.25 | 3.9966 | 0 | 20.54 / 20.35 | 22.75 / 22.58 |
| 2048×1024 | 64 | 8.375 | 0 / 0 | 0.649 / 0.653 | -0.65% | 8.5 | 0.25 | 8.375 | 0 | 10.81 / 10.72 | 5.48 / 5.35 |
| 2048×1024 | 64 | 8.75 | 0 / 0 | 0.643 / 0.648 | -0.72% | 8.5 | 0.25 | 8.75 | 0 | 4.28 / 4.28 | 0.00 / 0.00 |
| 2048×1024 | 512 | 4 | 0 / 0 | 1.961 / 1.961 | 0.03% | 18.4062 | 2 | 3.8018 | 0 | 26.16 / 27.50 | 35.35 / 35.41 |
| 2048×1024 | 512 | 11 | 0 / 0 | 1.106 / 1.111 | -0.47% | 12 | 2 | 11 | 0 | 11.49 / 10.87 | 12.78 / 12.75 |
| 2048×1024 | 512 | 14 | 0 / 0 | 1.133 / 1.132 | 0.07% | 12 | 2 | 14 | 0 | 9.99 / 9.80 | 0.00 / 0.00 |
| 2048×1024 | 2048 | 4 | 64 / 256 | 7.222 / 7.242 | -0.28% | 52.5625 / 50 | 7.75 / 7 | 3.993 / 3.9966 | 8 | 35.87 / 31.26 | 65.57 / 51.62 |
| 2048×1024 | 2048 | 20 | 0 / 8 | 2.885 / 2.872 | 0.46% | 24 / 23.9375 | 8 / 7.9688 | 20 / 19.9531 | 0 | 14.89 / 14.27 | 19.94 / 19.07 |
| 2048×1024 | 2048 | 32 | 0 / 0 | 2.715 / 2.724 | -0.33% | 24 | 8 | 32 | 0 | 10.74 / 10.90 | 0.00 / 0.00 |

Replay the saved runs in `history/reused-worker` with
`python3 -B benchmarks/performance/reused_worker.py`. Each of three
processes used two warmups and nine timed calls per case. All 486 timed
outputs matched the CPU reference exactly. Each budget starts a fresh
session. Only tiled cases get a stable weight key so full-budget controls
still upload every call. The calibration uses the same historical
standalone costs as #128 and measures concurrent candidates before the
final runs. To reproduce on black, run the following from the repository root.

```sh
out=$(mktemp -d)
cargo build --locked --release -p tensor-engine-runtime -p tensor-engine-cuda --example tiled_matmul --example reused_worker
worker=target/release/examples/reused_worker
bin=target/release/examples/tiled_matmul
"$worker" --launch > "$out/worker.txt"
"$worker" > "$out/worker.csv"
python3 -B benchmarks/performance/share_calibration.py "$out" > "$out/initial.txt"
for r in 8 16 32 64 128 256 512 1024; do
    "$bin" "$out/initial.txt" --pipeline --keyed --probe="$r" > "$out/probe$r.csv"
done
python3 -B benchmarks/performance/share_calibration.py "$out" > "$out/share.txt"
for i in 1 2 3; do
    "$bin" "$out/share.txt" --pipeline --keyed > "$out/tiles$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/reuse" "$bin" "$out/share.txt" --pipeline --keyed --trace
python3 -B benchmarks/performance/reused_worker.py "$out"
```

## Planning for worker startup and packing

On black, fresh processes measured median worker construction at 40.594 µs
and median CPU packing at 1.855 and 3.057 ms for K=1024 and K=2048.
The model reuses #130's warm calibration. Startup delays both branches.
Packing competes with GPU work on the first call and disappears on a hit.

- For 2048 rows at 2 MiB, the first CPU block fell from 256 to 64 rows.
  Median time fell 56.92%, with 2.906 MiB more total traffic. The three
  #130 first calls ranged from 6.083 to 12.477 ms, versus 5.044 to
  5.425 ms here. The size of the gain is uncertain.
- At 4 MiB with twice the inner dimension, the first CPU block fell
  from 256 to 128 rows. Median time fell 15.48% with 1.625 MiB more traffic.
  Both products resumed 256 CPU rows on the next call. Repeated elapsed
  times changed by less than 1% and kernel coverage fell in both cases.
- Startup outweighed the projected benefit of eight rows at 12 and 20 MiB.
  These cases stayed on the GPU throughout. The largest steady slowdown
  (2.86%) was at 512 rows and 2 MiB, with no CPU work in either version.

Pairs show saved #130 / current measurements. Single values are unchanged.
CPU share is by rows, with the remainder on GPU. GPU peak is logical
device memory and panels are retained CPU capacity. Kernel active is the
fraction of the GPU event interval covered by kernels, not SM occupancy.
The first call is profiled on a fresh session in each of three processes.
It includes setup and may share CUDA context state with earlier shapes.
Repeated times are the median of three process medians over calls 3–11.
Call 2 records the new split. All 594 calls matched the CPU reference.
Nsight Systems coverage uses call 1 and the median of calls 3–4 from a
separate trace. The replay checks transfers against both traces.

### First call

| K×N | M | Budget MiB | Time ms | Saved | CPU % | H2D MiB | D2H MiB | GPU peak MiB | Panels MiB | Kernel active % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 64 | 2 | 28.768 / 28.046 | 2.51% | 0 | 4.25 | 0.25 | 1.9973 | 0 | 0.35 / 0.35 |
| 1024×1024 | 64 | 4.25 | 2.450 / 2.401 | 2.02% | 0 | 4.25 | 0.25 | 4.25 | 0 | 1.36 / 1.38 |
| 1024×1024 | 64 | 4.5 | 1.043 / 1.012 | 3.00% | 0 | 4.25 | 0.25 | 4.5 | 0 | 1.56 / 1.58 |
| 1024×1024 | 512 | 2 | 1.259 / 1.285 | -2.11% | 0 | 9.3398 | 2 | 1.835 | 0 | 27.71 / 22.24 |
| 1024×1024 | 512 | 6 | 0.750 / 0.752 | -0.28% | 0 | 6 | 2 | 6 | 0 | 9.88 / 9.58 |
| 1024×1024 | 512 | 8 | 0.742 / 0.745 | -0.40% | 0 | 6 | 2 | 8 | 0 | 8.13 / 7.73 |
| 1024×1024 | 2048 | 2 | 12.364 / 5.326 | 56.92% | 12.5 / 3.125 | 24.125 / 26.2812 | 7 / 7.75 | 1.9976 / 1.9996 | 4 | 32.05 / 28.93 |
| 1024×1024 | 2048 | 12 | 3.155 / 3.150 | 0.16% | 0.3906 / 0 | 11.9688 / 12 | 7.9688 / 8 | 11.9688 / 12 | 0 | 11.94 / 11.14 |
| 1024×1024 | 2048 | 20 | 1.876 / 1.859 | 0.90% | 0 | 12 | 8 | 20 | 0 | 6.85 / 6.65 |
| 2048×1024 | 64 | 4 | 0.884 / 0.897 | -1.38% | 0 | 8.5 | 0.25 | 3.9966 | 0 | 19.30 / 17.68 |
| 2048×1024 | 64 | 8.375 | 0.686 / 0.672 | 2.01% | 0 | 8.5 | 0.25 | 8.375 | 0 | 10.43 / 9.98 |
| 2048×1024 | 64 | 8.75 | 0.688 / 0.679 | 1.35% | 0 | 8.5 | 0.25 | 8.75 | 0 | 4.02 / 3.76 |
| 2048×1024 | 512 | 4 | 2.461 / 2.445 | 0.67% | 0 | 18.4062 | 2 | 3.8018 | 0 | 25.96 / 23.06 |
| 2048×1024 | 512 | 11 | 1.133 / 1.137 | -0.38% | 0 | 12 | 2 | 11 | 0 | 11.28 / 10.77 |
| 2048×1024 | 512 | 14 | 1.161 / 1.146 | 1.35% | 0 | 12 | 2 | 14 | 0 | 9.81 / 9.29 |
| 2048×1024 | 2048 | 4 | 10.200 / 8.622 | 15.48% | 12.5 / 6.25 | 50 / 51.125 | 7 / 7.5 | 3.9966 / 3.9975 | 8 | 30.31 / 32.62 |
| 2048×1024 | 2048 | 20 | 5.703 / 5.690 | 0.23% | 0.3906 / 0 | 23.9375 / 24 | 7.9688 / 8 | 19.9531 / 20 | 0 | 14.36 / 13.90 |
| 2048×1024 | 2048 | 32 | 2.768 / 2.781 | -0.45% | 0 | 24 | 8 | 32 | 0 | 10.65 / 9.95 |

### Repeated calls

| K×N | M | Budget MiB | Time ms | Saved | CPU % | H2D MiB | D2H MiB | GPU peak MiB | Panels MiB | Kernel active % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 64 | 2 | 0.461 / 0.468 | -1.70% | 0 | 4.25 | 0.25 | 1.9973 | 0 | 19.56 / 18.27 |
| 1024×1024 | 64 | 4.25 | 0.374 / 0.374 | 0.11% | 0 | 4.25 | 0.25 | 4.25 | 0 | 10.36 / 10.07 |
| 1024×1024 | 64 | 4.5 | 0.360 / 0.358 | 0.71% | 0 | 4.25 | 0.25 | 4.5 | 0 | 4.72 / 4.41 |
| 1024×1024 | 512 | 2 | 1.197 / 1.232 | -2.86% | 0 | 9.3398 | 2 | 1.835 | 0 | 28.40 / 26.64 |
| 1024×1024 | 512 | 6 | 0.729 / 0.732 | -0.40% | 0 | 6 | 2 | 6 | 0 | 10.01 / 9.80 |
| 1024×1024 | 512 | 8 | 0.697 / 0.699 | -0.31% | 0 | 6 | 2 | 8 | 0 | 8.77 / 8.47 |
| 1024×1024 | 2048 | 2 | 3.841 / 3.819 | 0.58% | 12.5 | 24.125 | 7 | 1.9976 | 4 | 33.78 / 31.21 |
| 1024×1024 | 2048 | 12 | 1.863 / 1.845 | 0.97% | 0.3906 / 0 | 11.9688 / 12 | 7.9688 / 8 | 11.9688 / 12 | 0 | 12.13 / 11.24 |
| 1024×1024 | 2048 | 20 | 1.674 / 1.668 | 0.36% | 0 | 12 | 8 | 20 | 0 | 9.06 / 8.76 |
| 2048×1024 | 64 | 4 | 0.837 / 0.819 | 2.11% | 0 | 8.5 | 0.25 | 3.9966 | 0 | 20.35 / 19.37 |
| 2048×1024 | 64 | 8.375 | 0.653 / 0.648 | 0.80% | 0 | 8.5 | 0.25 | 8.375 | 0 | 10.72 / 10.18 |
| 2048×1024 | 64 | 8.75 | 0.648 / 0.638 | 1.59% | 0 | 8.5 | 0.25 | 8.75 | 0 | 4.28 / 4.06 |
| 2048×1024 | 512 | 4 | 1.961 / 1.957 | 0.20% | 0 | 18.4062 | 2 | 3.8018 | 0 | 27.50 / 25.76 |
| 2048×1024 | 512 | 11 | 1.111 / 1.111 | 0.02% | 0 | 12 | 2 | 11 | 0 | 10.87 / 11.19 |
| 2048×1024 | 512 | 14 | 1.132 / 1.135 | -0.23% | 0 | 12 | 2 | 14 | 0 | 9.80 / 9.59 |
| 2048×1024 | 2048 | 4 | 7.242 / 7.208 | 0.46% | 12.5 | 50 | 7 | 3.9966 | 8 | 31.26 / 30.26 |
| 2048×1024 | 2048 | 20 | 2.872 / 2.900 | -0.97% | 0.3906 / 0 | 23.9375 / 24 | 7.9688 / 8 | 19.9531 / 20 | 0 | 14.27 / 13.75 |
| 2048×1024 | 2048 | 32 | 2.724 / 2.725 | -0.03% | 0 | 24 | 8 | 32 | 0 | 10.90 / 9.30 |

Replay the archived measurements with
`python3 -B benchmarks/performance/matmul_setup.py`. To collect a new
comparison using the same warm calibration, run from the repository root.

```sh
out=$(mktemp -d)
cargo build --locked --release -p tensor-engine-runtime -p tensor-engine-cuda --example tiled_matmul --example reused_worker
worker=target/release/examples/reused_worker
bin=target/release/examples/tiled_matmul
echo k,n,start_ns,pack_ns > "$out/setup.csv"
for i in $(seq 31); do
    for k in 1024 2048; do
        "$worker" --setup "$k" >> "$out/setup.csv"
    done
done
python3 -B benchmarks/performance/share_calibration.py benchmarks/performance/history/reused-worker > "$out/share.txt"
python3 -B benchmarks/performance/setup_calibration.py "$out/setup.csv" >> "$out/share.txt"
for i in 1 2 3; do
    "$bin" "$out/share.txt" --pipeline --keyed --phases > "$out/tiles$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/phase" "$bin" "$out/share.txt" --pipeline --keyed --phases --trace
python3 -B benchmarks/performance/matmul_setup.py "$out"
```

## Concurrent tiled MatMul

On black (i7-14700KF, RTX 4070 Ti SUPER), compare the #131 planner
with a shared cost model that prices contention. Each client runs a
separate CUDA device handle and session on the same GPU, with its own
immutable weights, worker and per-session budget. All clients in a case
run the same shape. The control uses the same executable with no load
samples. The #131 archive lacks concurrent runs, so the control was
measured here. Both use the saved single-session calibration.

Training sweeps GPU-only and 64, 128, 256 and, for the larger products,
512 CPU rows at each concurrent load. The archived pilot uses one batch of
nine calls per client after two warmups. The calibration script can
pool multiple batches, excluding idle gaps between runs. The split must beat the GPU lower
quartile using both its upper-quartile latency and elapsed batch time
per call per session. The runtime applies worker and packing costs
before choosing. Clients can observe different active counts as they
start or finish. No session count hint is passed to the planner.

### Preliminary results under uncontrolled load

Other work was reported on black during follow-up testing. The overlap
with these runs is unknown. Treat all timing differences as provisional.
At eight sessions, 512×2048×1024 and 4 MiB per client, CPU share rose
from zero to 24% and payload fell from 20.41 to 12.59 MiB per call.
Throughput rose 18.22%. At two sessions, 2048×2048×1024 and 20 MiB,
throughput fell 14.45% and p95 rose from 5.79 to 9.40 ms. Even identical
GPU-only decisions showed large timing differences. See the [follow-up with alternating order](#contention-retest-on-black)
for the repeat measurements.
The interrupted follow-up sweep is excluded.

### Reading the measurements

Pairs show control / contention-aware results. A single value is
unchanged. Each of three separate evaluation processes per mode runs
two warmups and nine back-to-back calls per session after a barrier.
Throughput is the median of total calls divided by time from first start
to last completion. Latency percentiles pool the timed calls. CPU share
is mean CPU rows divided by M. The GPU computes the remaining rows.
DMA is mean upload plus download payload per call. GPU peak is maximum
logical device usage per session. Panels are maximum retained host
panel capacity per session. Neither is a process-wide allocator peak.
Kernel active is the union of CUDA kernel intervals over the first to
last GPU activity in a separate Nsight Systems run of five calls per
session including warmups. It measures time coverage, not SM occupancy.
The replay checks aggregate transfer bytes against both traces.

| Sessions | M×K×N | MiB | Calls/s | Change | p50 ms | p95 ms | CPU % | DMA MiB | GPU peak MiB | Panels MiB | Kernel active % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512×1024×1024 | 2 | 819.0 / 816.8 | -0.27% | 1.22 / 1.22 | 1.40 / 1.30 | 0.0 | 11.34 | 1.8350 | 0.00 | 5.3 / 5.3 |
| 1 | 512×1024×1024 | 6 | 1367.4 / 1352.3 | -1.10% | 0.74 / 0.73 | 0.76 / 1.12 | 0.0 | 8.00 | 6.0000 | 0.00 | 7.5 / 7.5 |
| 1 | 512×2048×1024 | 4 | 503.3 / 506.1 | +0.56% | 1.99 / 1.97 | 2.20 / 2.03 | 0.0 | 20.41 | 3.8018 | 0.00 | 23.7 / 17.4 |
| 1 | 512×2048×1024 | 11 | 893.7 / 910.9 | +1.93% | 1.11 / 1.10 | 1.15 / 1.69 | 0.0 | 14.00 | 11.0000 | 0.00 | 9.4 / 9.2 |
| 1 | 2048×1024×1024 | 2 | 262.4 / 258.9 | -1.34% | 3.81 / 3.85 | 4.11 / 3.95 | 12.5 | 31.12 | 1.9976 | 4.00 | 27.3 / 27.6 |
| 1 | 2048×1024×1024 | 12 | 578.1 / 568.7 | -1.62% | 1.75 / 1.75 | 1.84 / 1.80 | 0.0 | 20.00 | 12.0000 | 0.00 | 10.7 / 8.4 |
| 1 | 2048×2048×1024 | 4 | 141.8 / 143.5 | +1.19% | 7.05 / 7.03 | 7.50 / 10.37 | 12.5 | 57.00 | 3.9966 | 8.00 | 27.9 / 26.0 |
| 1 | 2048×2048×1024 | 20 | 353.8 / 354.2 | +0.11% | 2.82 / 2.84 | 3.58 / 2.98 | 0.0 | 32.00 | 20.0000 | 0.00 | 11.2 / 12.6 |
| 2 | 512×1024×1024 | 2 | 964.8 / 1137.8 | +17.93% | 1.67 / 1.65 | 3.32 / 1.78 | 0.0 | 11.34 | 1.8350 | 0.00 | 27.2 / 33.7 |
| 2 | 512×1024×1024 | 6 | 1495.3 / 1408.6 | -5.80% | 1.34 / 1.34 | 2.04 / 1.97 | 0.0 | 8.00 | 6.0000 | 0.00 | 8.8 / 8.0 |
| 2 | 512×2048×1024 | 4 | 632.3 / 653.1 | +3.30% | 3.15 / 3.03 | 3.43 / 6.38 | 0.0 | 20.41 | 3.8018 | 0.00 | 27.3 / 34.4 |
| 2 | 512×2048×1024 | 11 | 941.1 / 918.2 | -2.44% | 2.09 / 2.10 | 2.88 / 2.74 | 0.0 | 14.00 | 11.0000 | 0.00 | 6.7 / 10.7 |
| 2 | 2048×1024×1024 | 2 | 354.6 / 355.8 | +0.31% | 5.52 / 5.64 | 7.04 / 6.18 | 12.5 | 31.12 | 1.9976 | 4.00 | 38.2 / 41.7 |
| 2 | 2048×1024×1024 | 12 | 651.0 / 659.3 | +1.26% | 3.06 / 3.01 | 3.38 / 4.35 | 0.0 | 20.00 | 12.0000 | 0.00 | 11.0 / 11.5 |
| 2 | 2048×2048×1024 | 4 | 202.9 / 205.0 | +1.06% | 9.71 / 9.66 | 10.73 / 20.14 | 12.5 | 57.00 | 3.9966 | 8.00 | 35.2 / 38.8 |
| 2 | 2048×2048×1024 | 20 | 433.1 / 370.5 | -14.45% | 4.57 / 5.05 | 5.79 / 9.40 | 0.0 / 2.7 | 32.00 / 31.35 | 20.0000 / 19.9531 | 0.00 / 8.00 | 13.7 / 13.8 |
| 4 | 512×1024×1024 | 2 | 1207.2 / 1192.9 | -1.19% | 3.25 / 3.31 | 3.67 / 4.29 | 0.0 | 11.34 | 1.8350 | 0.00 | 30.5 / 40.0 |
| 4 | 512×1024×1024 | 6 | 1493.8 / 1468.7 | -1.68% | 2.56 / 2.69 | 3.49 / 4.13 | 0.0 | 8.00 | 6.0000 | 0.00 | 7.4 / 9.4 |
| 4 | 512×2048×1024 | 4 | 642.7 / 741.5 | +15.38% | 6.17 / 4.70 | 6.66 / 7.42 | 0.0 / 22.1 | 20.41 / 12.97 | 3.8018 / 3.9951 | 0.00 / 8.00 | 29.2 / 42.4 |
| 4 | 512×2048×1024 | 11 | 910.5 / 919.5 | +0.99% | 4.12 / 4.15 | 5.35 / 6.18 | 0.0 | 14.00 | 11.0000 | 0.00 | 9.4 / 11.2 |
| 4 | 2048×1024×1024 | 2 | 387.8 / 388.8 | +0.26% | 10.31 / 10.35 | 10.97 / 11.17 | 12.5 | 31.12 | 1.9976 | 4.00 | 37.6 / 51.3 |
| 4 | 2048×1024×1024 | 12 | 644.1 / 633.9 | -1.59% | 6.00 / 6.20 | 7.33 / 8.77 | 0.0 | 20.00 | 12.0000 | 0.00 | 9.7 / 11.4 |
| 4 | 2048×2048×1024 | 4 | 212.4 / 214.6 | +1.03% | 18.40 / 17.55 | 21.27 / 23.55 | 12.5 / 23.7 | 57.00 / 48.63 | 3.9966 | 8.00 | 34.7 / 45.8 |
| 4 | 2048×2048×1024 | 20 | 438.8 / 419.6 | -4.38% | 8.89 / 8.85 | 11.97 / 12.34 | 0.0 / 0.5 | 32.00 / 31.87 | 20.0000 | 0.00 / 8.00 | 13.2 / 13.3 |
| 8 | 512×1024×1024 | 2 | 1128.3 / 1320.2 | +17.00% | 6.96 / 5.70 | 8.06 / 8.06 | 0.0 / 19.2 | 11.34 / 8.00 | 1.8350 / 1.9995 | 0.00 / 4.00 | 32.1 / 31.8 |
| 8 | 512×1024×1024 | 6 | 1367.1 / 1376.5 | +0.69% | 5.54 / 5.56 | 7.97 / 8.45 | 0.0 | 8.00 | 6.0000 | 0.00 | 7.6 / 7.4 |
| 8 | 512×2048×1024 | 4 | 620.5 / 733.6 | +18.22% | 12.74 / 10.19 | 14.96 / 12.90 | 0.0 / 24.0 | 20.41 / 12.59 | 3.8018 / 3.9951 | 0.00 / 8.00 | 30.2 / 40.4 |
| 8 | 512×2048×1024 | 11 | 828.2 / 818.0 | -1.23% | 9.18 / 9.07 | 14.59 / 13.85 | 0.0 | 14.00 | 11.0000 | 0.00 | 10.7 / 11.7 |
| 8 | 2048×1024×1024 | 2 | 380.5 / 388.7 | +2.16% | 20.29 / 20.25 | 23.95 / 22.45 | 12.5 | 31.12 | 1.9976 | 4.00 | 48.3 / 50.7 |
| 8 | 2048×1024×1024 | 12 | 629.1 / 588.9 | -6.38% | 12.32 / 12.72 | 17.36 / 19.12 | 0.0 | 20.00 | 12.0000 | 0.00 | 11.4 / 10.3 |
| 8 | 2048×2048×1024 | 4 | 202.5 / 206.6 | +2.03% | 39.13 / 38.54 | 45.03 / 41.54 | 12.5 / 2.0 | 57.00 / 60.91 | 3.9966 | 8.00 | 42.8 / 47.1 |
| 8 | 2048×2048×1024 | 20 | 407.4 / 416.6 | +2.26% | 18.91 / 18.74 | 27.36 / 25.60 | 0.0 / 0.1 | 32.00 / 31.97 | 20.0000 | 0.00 / 8.00 | 13.5 / 12.5 |

Replay the saved comparison with
`python3 -B benchmarks/performance/concurrent_matmul.py`.
The archive includes per-call intervals, split decisions, directional
bytes, logical peaks, training samples and extracted GPU events.
Reproduce from the repository root on black as follows.

```sh
out=$(mktemp -d)
perf=benchmarks/performance
cargo build --locked --release -p tensor-engine-cuda --example concurrent_matmul
bin=target/release/examples/concurrent_matmul
python3 -B "$perf/share_calibration.py" "$perf/history/reused-worker" > "$out/base.txt"
python3 -B "$perf/setup_calibration.py" "$perf/history/matmul-setup/setup.csv" >> "$out/base.txt"
"$bin" "$out/base.txt" --train > "$out/train.csv"
cp "$out/base.txt" "$out/final.txt"
python3 -B "$perf/contention_calibration.py" "$out"/train*.csv >> "$out/final.txt"
for mode in base final; do
    for i in 1 2 3; do
        "$bin" "$out/$mode.txt" > "$out/$mode$i.csv"
    done
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
        -o "$out/$mode" "$bin" "$out/$mode.txt" --trace > "$out/$mode.log" 2>&1
    grep -E '^(sessions|[1248],)' "$out/$mode.log" > "$out/$mode-trace.csv"
done
python3 -B "$perf/concurrent_matmul.py" "$out"
```

### Contention retest on black

The original 14.45% throughput loss was not a stable estimate. Heavy
background work alone cannot explain the pattern. The original load
table still produced large individual losses under light load. We lack
a synchronized load log from the pilot and cannot attribute a specific
fraction to other work.

The affected case had two sessions, M×K×N of 2048×2048×1024 and 20 MiB
per session. Before testing, GPU utilization was 0% and CPU idle was 92%.
Median CPU idle during the focused test was 94% including the benchmark.
The control and both variants used the same executable. Each of six
execution orders ran four times. Each process ran two warmups and nine
timed calls per session. Latency percentiles pool 432 calls per mode.

| Mode | Median calls/s | p50 ms | p95 ms | CPU share | Median paired change | Wins | Losses ≥14.45% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control without contention samples | 393.81 | 4.76 | 6.04 | 0% | — | — | — |
| Original contention table | 382.38 | 5.05 | 7.22 | 2.97% | −4.94% | 7/24 | 4/24 |
| Three fresh calibration batches | 397.28 | 4.70 | 6.04 | 0% | +0.15% | 12/24 | 0/24 |

The original table often assigned 64 rows to the CPU. Fresh training
priced that split at 4.764 ms including batch completion, above the
GPU control threshold of 4.473 ms. Both the recalibrated planner and
the control kept all rows on the GPU. The paired median uses individual
throughput ratios. The pilot's −14.45% used the ratio of medians, which
was −2.90% with the original table and +0.88% after recalibration here.
The paired differences varied substantially. Order-statistic intervals
for the median (97.73% under independent pairs) span −8.48% to +0.09%
and −2.22% to +2.09% respectively. Neither excludes zero.

#### Repeat sweep

The table compares the control with fresh calibration. Four pairs of
processes alternated order AB, BA, AB, BA. Each cell uses the same
definitions as the pilot, with four process runs instead of three.
A separate four-pair sweep kept the original calibration fixed.
At 512×2048×1024 and 4 MiB, throughput rose 10.70% with four clients
and 16.46% with eight. Four-client p95 increased from 6.74 to 8.66 ms.
Across multi-session cases the worst throughput change was −3.53%.
The full sweep includes a single-session −8.85% with identical GPU-only
placement. The measurements do not show a uniform gain.

| Sessions | M×K×N | MiB | Calls/s | Change | p50 ms | p95 ms | CPU % | DMA MiB | GPU peak MiB | Panels MiB | Kernel active % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512×1024×1024 | 2 | 840.5 / 833.4 | -0.85% | 1.19 / 1.19 | 1.26 / 1.31 | 0.0 | 11.34 | 1.8350 | 0.00 | 4.9 / 5.3 |
| 1 | 512×1024×1024 | 6 | 1373.9 / 1359.2 | -1.07% | 0.73 / 0.73 | 0.75 / 1.10 | 0.0 | 8.00 | 6.0000 | 0.00 | 7.2 / 8.0 |
| 1 | 512×2048×1024 | 4 | 498.8 / 500.6 | +0.38% | 1.99 / 1.99 | 2.09 / 2.12 | 0.0 | 20.41 | 3.8018 | 0.00 | 23.0 / 25.7 |
| 1 | 512×2048×1024 | 11 | 899.2 / 819.6 | -8.85% | 1.11 / 1.12 | 1.14 / 1.71 | 0.0 | 14.00 | 11.0000 | 0.00 | 9.5 / 10.4 |
| 1 | 2048×1024×1024 | 2 | 265.2 / 242.9 | -8.40% | 3.77 / 3.84 | 3.87 / 8.63 | 12.5 | 31.12 | 1.9976 | 4.00 | 27.5 / 28.5 |
| 1 | 2048×1024×1024 | 12 | 568.7 / 571.0 | +0.41% | 1.75 / 1.74 | 1.84 / 1.81 | 0.0 | 20.00 | 12.0000 | 0.00 | 10.4 / 11.2 |
| 1 | 2048×2048×1024 | 4 | 140.7 / 141.4 | +0.48% | 7.12 / 7.07 | 7.49 / 7.31 | 12.5 | 57.00 | 3.9966 | 8.00 | 28.2 / 30.3 |
| 1 | 2048×2048×1024 | 20 | 353.4 / 352.4 | -0.26% | 2.84 / 2.84 | 3.22 / 2.88 | 0.0 | 32.00 | 20.0000 | 0.00 | 11.1 / 13.3 |
| 2 | 512×1024×1024 | 2 | 1140.1 / 1199.6 | +5.22% | 1.68 / 1.66 | 2.13 / 1.77 | 0.0 | 11.34 | 1.8350 | 0.00 | 33.5 / 26.0 |
| 2 | 512×1024×1024 | 6 | 1371.2 / 1422.9 | +3.77% | 1.35 / 1.37 | 1.93 / 1.84 | 0.0 | 8.00 | 6.0000 | 0.00 | 8.6 / 9.5 |
| 2 | 512×2048×1024 | 4 | 655.2 / 654.7 | -0.09% | 3.03 / 3.03 | 3.26 / 3.30 | 0.0 | 20.41 | 3.8018 | 0.00 | 33.3 / 30.1 |
| 2 | 512×2048×1024 | 11 | 948.6 / 960.9 | +1.30% | 2.07 / 2.05 | 3.10 / 2.83 | 0.0 | 14.00 | 11.0000 | 0.00 | 10.3 / 9.5 |
| 2 | 2048×1024×1024 | 2 | 353.7 / 346.9 | -1.92% | 5.59 / 5.69 | 5.92 / 5.90 | 12.5 | 31.12 | 1.9976 | 4.00 | 38.4 / 40.5 |
| 2 | 2048×1024×1024 | 12 | 652.0 / 651.2 | -0.12% | 3.06 / 3.06 | 3.33 / 3.33 | 0.0 | 20.00 | 12.0000 | 0.00 | 12.0 / 12.9 |
| 2 | 2048×2048×1024 | 4 | 203.5 / 198.7 | -2.37% | 9.67 / 9.84 | 11.67 / 10.86 | 12.5 | 57.00 | 3.9966 | 8.00 | 40.0 / 34.0 |
| 2 | 2048×2048×1024 | 20 | 438.6 / 437.1 | -0.35% | 4.43 / 4.48 | 5.91 / 5.94 | 0.0 | 32.00 | 20.0000 | 0.00 | 13.6 / 9.9 |
| 4 | 512×1024×1024 | 2 | 1206.6 / 1208.8 | +0.18% | 3.29 / 3.27 | 3.59 / 4.15 | 0.0 | 11.34 | 1.8350 | 0.00 | 42.2 / 41.8 |
| 4 | 512×1024×1024 | 6 | 1348.8 / 1443.0 | +6.98% | 2.58 / 2.64 | 4.15 / 3.45 | 0.0 | 8.00 | 6.0000 | 0.00 | 9.4 / 9.1 |
| 4 | 512×2048×1024 | 4 | 641.6 / 710.2 | +10.70% | 6.21 / 4.88 | 6.74 / 8.66 | 0.0 / 20.8 | 20.41 / 13.82 | 3.8018 / 3.9927 | 0.00 / 8.00 | 35.6 / 40.1 |
| 4 | 512×2048×1024 | 11 | 919.3 / 907.6 | -1.27% | 4.26 / 4.24 | 5.91 / 5.87 | 0.0 | 14.00 | 11.0000 | 0.00 | 10.1 / 10.8 |
| 4 | 2048×1024×1024 | 2 | 386.9 / 387.9 | +0.25% | 10.34 / 10.30 | 10.66 / 10.49 | 12.5 | 31.12 | 1.9976 | 4.00 | 48.2 / 54.0 |
| 4 | 2048×1024×1024 | 12 | 635.1 / 630.4 | -0.74% | 6.02 / 6.17 | 7.94 / 7.75 | 0.0 | 20.00 | 12.0000 | 0.00 | 12.2 / 11.7 |
| 4 | 2048×2048×1024 | 4 | 213.3 / 211.9 | -0.65% | 18.44 / 17.84 | 20.09 / 21.16 | 12.5 / 24.0 | 57.00 / 48.46 | 3.9966 | 8.00 | 46.6 / 43.7 |
| 4 | 2048×2048×1024 | 20 | 442.6 / 440.2 | -0.54% | 8.72 / 8.70 | 11.61 / 11.60 | 0.0 | 32.00 | 20.0000 | 0.00 | 15.5 / 14.6 |
| 8 | 512×1024×1024 | 2 | 1131.8 / 1132.0 | +0.02% | 6.98 / 6.97 | 7.87 / 7.99 | 0.0 | 11.34 | 1.8350 | 0.00 | 37.2 / 36.6 |
| 8 | 512×1024×1024 | 6 | 1358.2 / 1354.1 | -0.30% | 5.67 / 5.52 | 8.63 / 8.56 | 0.0 | 8.00 | 6.0000 | 0.00 | 7.6 / 8.7 |
| 8 | 512×2048×1024 | 4 | 620.4 / 722.6 | +16.46% | 12.78 / 9.95 | 14.53 / 14.04 | 0.0 / 23.8 | 20.41 / 12.88 | 3.8018 / 3.9927 | 0.00 / 8.00 | 30.7 / 36.4 |
| 8 | 512×2048×1024 | 11 | 817.6 / 801.8 | -1.94% | 9.38 / 9.28 | 13.75 / 13.79 | 0.0 | 14.00 | 11.0000 | 0.00 | 11.2 / 11.5 |
| 8 | 2048×1024×1024 | 2 | 386.2 / 388.5 | +0.60% | 20.37 / 20.21 | 23.27 / 22.79 | 12.5 | 31.12 | 1.9976 | 4.00 | 47.3 / 48.8 |
| 8 | 2048×1024×1024 | 12 | 624.3 / 602.2 | -3.53% | 12.43 / 12.77 | 16.64 / 17.57 | 0.0 | 20.00 | 12.0000 | 0.00 | 11.0 / 10.3 |
| 8 | 2048×2048×1024 | 4 | 201.7 / 204.8 | +1.51% | 39.21 / 38.80 | 44.91 / 41.93 | 12.5 / 1.7 | 57.00 / 61.09 | 3.9966 / 3.9975 | 8.00 | 41.2 / 48.2 |
| 8 | 2048×2048×1024 | 20 | 414.8 / 405.3 | -2.28% | 19.00 / 19.25 | 25.72 / 26.64 | 0.0 | 32.00 | 20.0000 | 0.00 | 14.2 / 14.4 |

Run `bash benchmarks/performance/repeat_contention.sh "$(mktemp -d)"`
on the CUDA host to repeat the experiment. For offline replay use
`python3 -B benchmarks/performance/contention_repeat.py` and
`python3 -B benchmarks/performance/concurrent_matmul.py benchmarks/performance/history/matmul-contention/repeat`.
The archive contains the original-table sweep (base and pilot), the
fresh-table sweep (control and final), three training batches, the
focused runs, system activity logs and extracted Nsight Systems events.

## Mixed-shape contention

On black (i7-14700KF and RTX 4070 Ti SUPER), compare #132's active
count with a shared model that also matches the live set of tiled
products. Half of the sessions run A and half run B. Each has a private
device handle on the same GPU. N is 1024 throughout. Budget pairs give
MiB per A and B session, respectively.

| Pair | A (M×K) | B (M×K) | Low | High |
| --- | --- | --- | --- | --- |
| 1 | 512×2048 | 2048×2048 | 4, 4 | 11, 20 |
| 2 | 512×1024 | 512×2048 | 2, 4 | 6, 11 |
| 3 | 512×1024 | 2048×2048 | 2, 4 | 6, 20 |
| 4 | 512×2048 | 2048×1024 | 4, 2 | 11, 12 |

### Calibration and evaluation

Reuse the #132 repeat calibration. For each mix measure four joint
placements in three separate processes. Each shape can use the GPU
alone or send a suffix to the CPU (128 of 512 rows or 256 of 2048).
Rank by median batch duration per call per client. Run four alternating
pairs against the count-based control to validate these decisions as
clients finish. Keep the 14 of 24 profiles with higher median throughput.
Unmeasured and rejected mixes fall back to the count model. A smaller
active set during a run may itself have a matching profile.

The results below come from four more paired processes per mode in
alternating order. Each session runs two warmups and nine timed calls
after a barrier. Each final output is checked against the CPU result.
Training and validation used the #132 branch with the benchmark changes.
Evaluation includes the intervening develop changes to the graph parser
and model API in both modes. The final calibration loader also permits
replacing repeated samples for a split. This sweep registered each split
once.

Pairs show #132 / mixed. A single value is unchanged at displayed
precision. Calls/s is median aggregate throughput from first start
through last completion. Latencies pool timed calls. CPU shares are
mean row fractions for each shape. DMA combines host uploads and
downloads per call. GPU peak and panels give maximum per-session
logical device bytes and retained CPU panel capacity in MiB. These
exclude driver allocations and transient host buffers. Active measures
kernel interval coverage across concurrent calls in a separate Nsight
Systems trace of five calls per client including warmups. It does not
measure SM occupancy. The replay checks transfer totals against CUDA
events.

### Findings

Median throughput changes across eight cases per concurrency were
−0.12%, +0.49% and +0.05% for two, four and eight sessions. The largest
gain (+4.05%) had identical GPU-only placement. The data do not show
a general speedup.

- Four sessions in pair 1 at 4 MiB gained 3.70%. Both workloads' p95
  improved despite a small increase in traffic.
- Four sessions in pair 2 at low budgets lost 2.15%. The CPU work
  shifted to A and peak host panels halved. B's p95 rose from 6.57
  to 6.96 ms.
- Aggregate latency can hide per-shape regressions. In pair 4 with four
  sessions at low budgets, combined p95 fell from 11.62 to 11.48 ms
  while A's p95 rose from 5.52 to 7.40 ms.

| Sessions | Pair | Budget | Calls/s | Change | p50 ms | p95 ms | CPU A % | CPU B % | DMA MiB | GPU peak MiB | Panels MiB | Active % |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | Low | 251.4 / 252.1 | +0.28% | 5.73 / 5.81 | 9.95 / 9.06 | 0.0 / 23.6 | 12.5 | 38.70 / 34.97 | 3.997 | 8.00 | 18.5 / 20.5 |
| 2 | 1 | High | 566.6 / 557.2 | -1.66% | 3.39 / 2.83 | 4.38 / 4.47 | 0.0 | 0.0 | 23.00 | 20.000 | 0.00 | 11.6 / 12.7 |
| 2 | 2 | Low | 829.3 / 820.8 | -1.04% | 2.36 / 2.37 | 2.64 / 3.26 | 0.0 | 0.0 | 15.87 | 3.802 | 0.00 | 32.5 / 34.1 |
| 2 | 2 | High | 1134.1 / 1180.0 | +4.05% | 1.68 / 1.69 | 2.60 / 2.17 | 0.0 | 0.0 | 11.00 | 11.000 | 0.00 | 9.8 / 9.7 |
| 2 | 3 | Low | 270.4 / 269.7 | -0.25% | 5.93 / 4.94 | 8.35 / 8.20 | 0.0 | 12.5 | 34.17 | 3.997 | 8.00 | 25.5 / 32.8 |
| 2 | 3 | High | 615.7 / 623.6 | +1.29% | 2.78 / 2.55 | 3.77 / 3.65 | 0.0 | 0.0 | 20.00 | 20.000 | 0.00 | 12.9 / 12.8 |
| 2 | 4 | Low | 393.8 | +0.01% | 3.45 / 3.34 | 7.76 / 7.68 | 0.0 | 12.5 | 25.77 | 3.802 | 4.00 | 30.9 / 30.4 |
| 2 | 4 | High | 766.3 / 762.1 | -0.54% | 2.58 / 2.57 | 3.30 / 3.07 | 0.0 | 0.0 | 17.00 | 12.000 | 0.00 | 9.8 / 12.0 |
| 4 | 1 | Low | 312.2 / 323.7 | +3.70% | 8.87 / 8.95 | 18.41 / 17.38 | 20.1 / 22.9 | 15.8 / 12.5 | 34.29 / 35.08 | 3.997 | 8.00 | 39.3 / 39.1 |
| 4 | 1 | High | 587.1 / 579.8 | -1.24% | 6.50 / 6.65 | 8.45 / 8.90 | 0.0 | 0.0 | 23.00 | 20.000 | 0.00 | 13.4 / 14.5 |
| 4 | 2 | Low | 901.3 / 881.9 | -2.15% | 4.25 / 4.31 | 5.81 / 6.25 | 0.0 / 22.6 | 17.9 / 0.0 | 13.02 / 13.91 | 3.995 / 3.802 | 8.00 / 4.00 | 38.1 / 35.4 |
| 4 | 2 | High | 1065.9 / 1065.7 | -0.02% | 3.50 / 3.60 | 5.34 / 5.26 | 0.0 | 0.0 | 11.00 | 11.000 | 0.00 | 8.7 / 9.8 |
| 4 | 3 | Low | 338.7 / 341.3 | +0.79% | 7.38 / 8.13 | 17.00 / 17.46 | 0.0 | 15.3 / 9.7 | 33.13 / 34.73 | 3.997 | 8.00 | 39.9 / 40.6 |
| 4 | 3 | High | 674.9 / 676.1 | +0.18% | 5.41 / 5.26 | 7.14 / 7.42 | 0.0 | 0.0 | 20.00 | 20.000 | 0.00 | 15.0 / 14.2 |
| 4 | 4 | Low | 492.2 / 499.2 | +1.41% | 5.60 | 11.62 / 11.48 | 22.6 / 23.3 | 12.5 | 22.20 / 22.09 | 3.993 | 8.00 | 47.8 / 46.1 |
| 4 | 4 | High | 757.8 / 770.2 | +1.64% | 5.04 / 5.03 | 7.39 / 6.72 | 0.0 | 0.0 | 17.00 | 12.000 | 0.00 | 12.3 / 11.0 |
| 8 | 1 | Low | 324.1 / 329.9 | +1.78% | 15.62 / 14.75 | 42.99 / 42.75 | 24.0 / 24.7 | 19.6 / 19.1 | 31.84 / 31.93 | 3.997 | 8.00 | 39.7 / 42.8 |
| 8 | 1 | High | 557.3 / 560.4 | +0.57% | 13.76 / 13.59 | 19.32 / 18.60 | 0.0 | 0.0 | 23.00 | 20.000 | 0.00 | 12.7 / 12.8 |
| 8 | 2 | Low | 903.2 / 898.1 | -0.57% | 8.48 / 8.42 | 11.59 / 11.67 | 0.0 | 24.0 / 23.6 | 12.08 / 12.14 | 3.993 | 8.00 | 33.8 / 37.2 |
| 8 | 2 | High | 1029.5 / 1045.3 | +1.54% | 7.31 / 7.42 | 10.97 / 11.42 | 0.0 | 0.0 | 11.00 | 11.000 | 0.00 | 11.4 |
| 8 | 3 | Low | 352.2 / 354.7 | +0.71% | 15.15 / 13.06 | 34.51 / 32.14 | 0.0 | 18.5 / 21.3 | 31.47 / 30.90 | 3.997 | 8.00 | 38.9 / 43.2 |
| 8 | 3 | High | 648.8 / 645.7 | -0.47% | 11.75 / 11.67 | 16.66 / 16.41 | 0.0 | 0.0 | 20.00 | 20.000 | 0.00 | 12.2 / 12.0 |
| 8 | 4 | Low | 527.0 / 522.3 | -0.89% | 9.29 / 10.10 | 29.88 / 28.58 | 24.5 / 24.3 | 12.5 | 21.89 / 21.92 | 3.993 | 8.00 | 45.1 / 44.8 |
| 8 | 4 | High | 711.5 / 707.9 | -0.50% | 10.72 / 10.74 | 15.53 / 15.23 | 0.0 | 0.0 | 17.00 | 12.000 | 0.00 | 10.7 / 11.5 |

#### Tail latency by workload

| Sessions | Pair | Budget | A p95 ms | B p95 ms |
| ---: | --- | --- | ---: | ---: |
| 2 | 1 | Low | 4.33 / 4.57 | 10.14 / 10.01 |
| 2 | 1 | High | 3.56 / 3.51 | 4.44 / 4.89 |
| 2 | 2 | Low | 2.51 / 3.32 | 3.21 / 2.58 |
| 2 | 2 | High | 2.63 / 2.17 | 1.99 / 2.62 |
| 2 | 3 | Low | 4.45 / 2.57 | 8.54 / 8.39 |
| 2 | 3 | High | 2.37 / 2.22 | 3.92 / 3.71 |
| 2 | 4 | Low | 2.86 / 2.93 | 7.92 / 7.72 |
| 2 | 4 | High | 2.81 / 2.87 | 3.39 / 3.08 |
| 4 | 1 | Low | 11.09 / 7.96 | 19.52 / 18.07 |
| 4 | 1 | High | 8.19 / 8.65 | 8.76 / 9.13 |
| 4 | 2 | Low | 5.81 / 5.42 | 6.57 / 6.96 |
| 4 | 2 | High | 5.34 / 5.26 | 5.38 / 5.30 |
| 4 | 3 | Low | 5.32 / 5.55 | 17.58 / 18.27 |
| 4 | 3 | High | 7.14 / 7.42 | 7.31 / 7.52 |
| 4 | 4 | Low | 5.52 / 7.40 | 13.02 / 12.54 |
| 4 | 4 | High | 7.39 / 6.29 | 7.39 / 6.85 |
| 8 | 1 | Low | 14.15 / 13.93 | 44.60 / 45.11 |
| 8 | 1 | High | 19.02 / 17.91 | 19.32 / 19.15 |
| 8 | 2 | Low | 12.13 / 11.83 | 11.40 / 11.54 |
| 8 | 2 | High | 10.65 / 11.07 | 11.50 / 11.45 |
| 8 | 3 | Low | 12.55 / 12.28 | 35.59 / 33.67 |
| 8 | 3 | High | 15.87 / 16.41 | 17.56 / 16.15 |
| 8 | 4 | Low | 11.70 / 11.75 | 30.60 / 31.12 |
| 8 | 4 | High | 14.32 / 14.68 | 16.16 / 15.57 |

For offline replay run `python3 -B benchmarks/performance/mixed_matmul.py`.
The archive in `history/mixed-matmul` keeps training and validation
separate from the `evaluation` timings and extracted CUDA intervals.
To repeat the complete experiment on a CUDA host from the repository
root run `bash benchmarks/performance/run_mixed.sh "$(mktemp -d)"`.

## Shared device budgets

These measurements cover the original #136 experiment based on #133.
The integrated version shares accounting with `DeviceBudgets`. The
historical timings do not measure the revised implementation.

On black, reuse the [mixed-shape pairs](#mixed-shape-contention),
calibration and independent-session results from #133. Keep each
session's request fixed. Full reserves from the sum of all requests.
Limited sets capacity to half that sum or the largest single request,
whichever is greater. With two clients this serializes execution.
A smaller active set can change CPU placement and transfer volume.

Across 24 cases, median throughput changes by −0.18% with full capacity
and −13.48% under pressure. The limited pool costs most with two clients.
For eight clients in pair 1 Low, peak reservations fall from 32 to 16 MiB.
A's p95 rises from 13.93 to 27.13 ms compared with independent sessions,
while B's falls from 45.11 to 37.77 ms. A FIFO queue bounds memory but
does not guarantee similar slowdowns. Historical comparisons include
run-to-run variation.

Triples give independent / full / limited. The last two columns give
full / limited only. Peak reservations include warmup and bound aggregate
logical usage. Call peak is the maximum logical device footprint of one
timed call. Neither measures process VRAM. The archive for independent
sessions lacks aggregate peak measurements.

Use four processes per mode, full then limited each round. Report median
aggregate calls/s, pooled nearest-rank p95 including queue time, mean
upload plus download per call and separate five-call Nsight Systems
kernel coverage (Active). Each session checks its last output against
CPU. The second table takes medians of per-case changes versus #133.

Replay with `python3 -B benchmarks/performance/shared_budget.py` using
`history/shared-budget`. Repeat on CUDA with
`bash benchmarks/performance/run_shared_budget.sh "$(mktemp -d)"`.

| Clients | Pair | Room | Calls/s | A p95 ms | B p95 ms | DMA MiB | Call peak MiB | Active % | Reserved peak MiB | Wait p95 ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | Low | 252.12 / 257.22 / 199.49 | 4.57 / 4.42 / 10.29 | 10.01 / 9.65 / 10.30 | 34.97 / 34.75 / 38.70 | 4.00 / 4.00 / 4.00 | 20.49 / 19.20 / 17.22 | 8.00 / 4.00 | 0.00 / 7.63 |
| 2 | 1 | High | 557.22 / 561.31 / 469.40 | 3.51 / 3.55 / 4.37 | 4.89 / 4.46 / 4.35 | 23.00 / 23.00 / 23.00 | 20.00 / 20.00 / 20.00 | 12.71 / 11.79 / 10.27 | 31.00 / 20.00 | 0.00 / 3.11 |
| 2 | 2 | Low | 820.76 / 804.20 / 512.02 | 3.32 / 2.47 / 5.10 | 2.58 / 2.67 / 5.24 | 15.87 / 15.87 / 15.87 | 3.80 / 3.80 / 3.80 | 34.08 / 28.15 / 19.30 | 6.00 / 4.00 | 0.00 / 2.84 |
| 2 | 2 | High | 1180.03 / 1163.67 / 965.73 | 2.17 / 2.25 / 2.51 | 2.62 / 2.00 / 2.52 | 11.00 / 11.00 / 11.00 | 11.00 / 11.00 / 11.00 | 9.75 / 10.29 / 7.26 | 17.00 / 11.00 | 0.00 / 1.32 |
| 2 | 3 | Low | 269.68 / 270.18 / 221.21 | 2.57 / 3.69 / 9.26 | 8.39 / 8.53 / 10.01 | 34.17 / 34.17 / 34.17 | 4.00 / 4.00 / 4.00 | 32.77 / 28.79 / 27.39 | 6.00 / 4.00 | 0.00 / 7.56 |
| 2 | 3 | High | 623.62 / 622.15 / 535.38 | 2.22 / 2.45 / 3.91 | 3.71 / 3.72 / 3.87 | 20.00 / 20.00 / 20.00 | 20.00 / 20.00 / 20.00 | 12.84 / 12.80 / 10.20 | 26.00 / 20.00 | 0.00 / 3.03 |
| 2 | 4 | Low | 393.81 / 391.71 / 291.70 | 2.93 / 5.44 / 10.86 | 7.72 / 7.62 / 10.74 | 25.77 / 25.77 / 25.77 | 3.80 / 3.80 / 3.80 | 30.40 / 31.38 / 24.35 | 6.00 / 4.00 | 0.00 / 4.34 |
| 2 | 4 | High | 762.11 / 757.01 / 605.78 | 2.87 / 2.89 / 4.64 | 3.08 / 3.16 / 4.65 | 17.00 / 17.00 / 17.00 | 12.00 / 12.00 / 12.00 | 12.01 / 9.37 / 9.59 | 23.00 / 12.00 | 0.00 / 3.28 |
| 4 | 1 | Low | 323.70 / 333.89 / 271.22 | 7.96 / 7.64 / 16.03 | 18.07 / 17.88 / 19.51 | 35.08 / 34.91 / 36.20 | 4.00 / 4.00 / 4.00 | 39.12 / 36.72 / 32.17 | 16.00 / 8.00 | 0.00 / 11.05 |
| 4 | 1 | High | 579.80 / 581.96 / 509.56 | 8.65 / 7.86 / 7.40 | 9.13 / 9.26 / 9.87 | 23.00 / 23.00 / 23.00 | 20.00 / 20.00 / 20.00 | 14.45 / 12.55 / 11.62 | 62.00 / 31.00 | 0.00 / 5.08 |
| 4 | 2 | Low | 881.89 / 869.25 / 681.13 | 5.42 / 5.62 / 5.70 | 6.96 / 6.34 / 7.48 | 13.91 / 14.09 / 15.87 | 3.80 / 3.80 / 3.80 | 35.39 / 33.53 / 30.87 | 12.00 / 6.00 | 0.00 / 3.27 |
| 4 | 2 | High | 1065.65 / 1068.96 / 1097.61 | 5.26 / 5.13 / 5.36 | 5.30 / 5.75 / 4.28 | 11.00 / 11.00 / 11.00 | 11.00 / 11.00 / 11.00 | 9.77 / 8.69 / 8.49 | 34.00 / 17.00 | 0.00 / 2.74 |
| 4 | 3 | Low | 341.34 / 344.85 / 248.87 | 5.55 / 5.34 / 10.27 | 18.27 / 17.55 / 17.72 | 34.73 / 34.79 / 34.17 | 4.00 / 4.00 / 4.00 | 40.56 / 40.18 / 30.44 | 12.00 / 6.00 | 0.00 / 8.68 |
| 4 | 3 | High | 676.13 / 682.53 / 589.53 | 7.42 / 5.85 / 6.26 | 7.52 / 8.07 / 7.91 | 20.00 / 20.00 / 20.00 | 20.00 / 20.00 / 20.00 | 14.16 / 14.14 / 12.23 | 52.00 / 26.00 | 0.00 / 4.03 |
| 4 | 4 | Low | 499.18 / 498.60 / 394.20 | 7.40 / 5.53 / 10.73 | 12.54 / 12.01 / 13.45 | 22.09 / 22.03 / 25.77 | 3.99 / 3.99 / 3.80 | 46.13 / 45.50 / 34.71 | 12.00 / 6.00 | 0.00 / 7.55 |
| 4 | 4 | High | 770.16 / 760.27 / 703.78 | 6.29 / 6.95 / 6.76 | 6.85 / 6.53 / 6.65 | 17.00 / 17.00 / 17.00 | 12.00 / 12.00 / 12.00 | 11.04 / 12.07 / 10.51 | 46.00 / 23.00 | 0.00 / 3.78 |
| 8 | 1 | Low | 329.86 / 333.19 / 308.39 | 13.93 / 13.44 / 27.13 | 45.11 / 44.20 / 37.77 | 31.93 / 31.49 / 31.75 | 4.00 / 4.00 / 4.00 | 42.83 / 41.71 / 39.90 | 32.00 / 16.00 | 0.00 / 18.03 |
| 8 | 1 | High | 560.44 / 544.87 / 536.81 | 17.91 / 19.19 / 16.54 | 19.15 / 19.72 / 18.22 | 23.00 / 23.00 / 23.00 | 20.00 / 20.00 / 20.00 | 12.80 / 12.71 / 11.70 | 124.00 / 62.00 | 0.00 / 9.83 |
| 8 | 2 | Low | 898.13 / 880.10 / 797.74 | 11.83 / 11.42 / 11.82 | 11.54 / 11.49 / 12.32 | 12.14 / 12.11 / 14.48 | 3.99 / 3.99 / 4.00 | 37.16 / 30.39 / 29.25 | 24.00 / 12.00 | 0.00 / 6.58 |
| 8 | 2 | High | 1045.32 / 1039.02 / 1008.73 | 11.07 / 10.99 / 10.09 | 11.45 / 10.08 / 9.93 | 11.00 / 11.00 / 11.00 | 11.00 / 11.00 / 11.00 | 11.45 / 10.71 / 8.00 | 68.00 / 34.00 | 0.00 / 5.91 |
| 8 | 3 | Low | 354.69 / 354.40 / 341.24 | 12.28 / 11.85 / 23.29 | 33.67 / 33.96 / 32.05 | 30.90 / 30.76 / 34.69 | 4.00 / 4.00 / 4.00 | 43.21 / 39.17 / 40.03 | 24.00 / 12.00 | 0.00 / 16.90 |
| 8 | 3 | High | 645.73 / 630.59 / 650.15 | 16.41 / 15.57 / 15.12 | 16.15 / 17.14 / 17.26 | 20.00 / 20.00 / 20.00 | 20.00 / 20.00 / 20.00 | 11.99 / 12.07 / 12.39 | 104.00 / 52.00 | 0.00 / 8.76 |
| 8 | 4 | Low | 522.31 / 529.39 / 480.17 | 11.75 / 12.04 / 19.02 | 31.12 / 26.86 / 22.35 | 21.92 / 21.84 / 22.94 | 3.99 / 3.99 / 4.00 | 44.79 / 45.17 / 40.98 | 24.00 / 12.00 | 0.00 / 11.96 |
| 8 | 4 | High | 707.89 / 675.34 / 700.26 | 14.68 / 14.78 / 13.30 | 15.57 / 16.46 / 14.07 | 17.00 / 17.00 / 17.00 | 12.00 / 12.00 / 12.00 | 11.50 / 9.82 / 9.27 | 92.00 / 46.00 | 0.00 / 8.26 |

| Pool | Clients | Calls/s Δ | A p95 Δ | B p95 Δ | DMA Δ | Call peak Δ | Active Δ (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 2 | -0.38% | +2.36% | -0.42% | +0.00% | +0.00% | -1.11 |
| Full | 4 | +0.34% | -3.93% | -2.49% | +0.00% | +0.00% | -0.85 |
| Full | 8 | -1.30% | -2.07% | +0.23% | -0.11% | +0.00% | -0.92 |
| Full | All | -0.18% | -1.56% | -0.73% | +0.00% | +0.00% | -1.00 |
| Limited | 2 | -19.34% | +68.92% | +11.78% | +0.00% | +0.00% | -2.95 |
| Limited | 4 | -14.51% | +6.41% | +6.18% | +0.00% | +0.00% | -3.68 |
| Limited | 8 | -4.00% | -3.86% | -7.26% | +0.00% | +0.00% | -3.05 |
| Limited | All | -13.48% | +34.71% | +3.54% | +0.00% | +0.00% | -3.05 |

## Branch prefetch

A GPU add feeds both a CPU matrix product and a chain of GPU matrix
products. A final GPU add joins the two results. The CPU product reads
a host-only weight. The GPU chain reuses a resident normalized Walsh
matrix, keeping its output nonzero even at depth 32. Both modes submit
the GPU chain before calling the CPU product. Blocking downloads the
shared input after the chain. Early starts the readback when the fork
is produced. Its pinned host allowance equals one intermediate.

On black (RTX 4070 Ti SUPER), alternate mode order for 15 pairs per
process, discard three warmup pairs and pool three processes. Each
time is the median of 36 calls. Check every result against CPU. GPU
peak counts logical device allocations. A separate Nsight Systems run
checks uploads and downloads including weight initialization. Overlap
is the median fraction of the early readback interval concurrent with a
kernel over three pairs. It excludes CPU computation.

| Rows | Width | GPU products | Blocking µs | Early µs | Time Δ | GPU peak MiB | D2H KiB | Early copy overlap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 512 | 1 | 224.1 | 212.1 | -5.34% | 1.188 | 128 | 0.0% |
| 32 | 512 | 8 | 295.4 | 243.3 | -17.61% | 1.188 | 128 | 0.0% |
| 32 | 512 | 32 | 536.6 | 373.5 | -30.40% | 1.188 | 128 | 0.0% |
| 128 | 512 | 1 | 581.5 | 579.4 | -0.36% | 1.750 | 512 | 0.0% |
| 128 | 512 | 8 | 648.3 | 597.1 | -7.90% | 1.750 | 512 | 0.0% |
| 128 | 512 | 32 | 871.0 | 722.8 | -17.01% | 1.750 | 512 | 0.0% |
| 256 | 1024 | 1 | 3856.5 | 4015.7 | +4.13% | 7.000 | 2048 | 41.6% |
| 256 | 1024 | 8 | 4042.3 | 4014.7 | -0.68% | 7.000 | 2048 | 68.6% |
| 256 | 1024 | 32 | 4588.9 | 3851.3 | -16.07% | 7.000 | 2048 | 68.5% |

The deep chains save 16–30% even when the readback completes before
the next GPU kernel. The CPU can consume it without draining the chain.
The shallow 256-row case costs 4.13% more despite partial DMA overlap.
These are synthetic branch timings. The option stays disabled by default.

Replay the stored intervals and samples with
`python3 -B benchmarks/performance/branch_prefetch.py`. To repeat on CUDA:

```sh
out=$(mktemp -d)
cargo build --locked --release -p tensor-engine-cuda --example branch_prefetch
bin=target/release/examples/branch_prefetch
for i in 1 2 3; do "$bin" > "$out/run$i.csv"; done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/dag" "$bin" --trace
python3 -B benchmarks/performance/branch_prefetch.py "$out"
```

## Shared model weights

Run on a CUDA host with the same device for both modes.

```sh
cargo run --release --locked -p tensor-engine-cuda --example shared_weights > weights.csv
python3 benchmarks/performance/shared_weights.py weights.csv
```

On black (RTX 4070 Ti SUPER), each synthetic model computes `(x W) V`
with 32 rows, width 1024 and two Float32 matrices of 4 MiB each.
All models share W and each has a different V. Compare isolated
`ModelCache` with WeightCost against `SharedModelCache` with allocation
LRU. This measures both policies end to end. It includes admission,
transfers, execution and readback. Each trial starts with empty weight
caches on a warmed device and sums 16 serialized round-robin calls.
Alternate mode order, discard two warmup trials per mode and report the
median of ten. Every output matched the first result for that model exactly.

[Saved traces](history/shared-weights/black.csv) show isolated → shared.
Traffic is cumulative. Peak counts live tensor and workspace bytes including
idle weights, excluding allocator reserves, context and host staging.

| Models | Budget MiB | Time ms | Change | H2D MiB | D2H MiB | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.25 | 1.627 → 1.633 | +0.32% | 10 → 10 | 2 → 2 | 8.25 → 8.25 |
| 1 | 12.25 | 1.619 → 1.636 | +1.02% | 10 → 10 | 2 → 2 | 8.25 → 8.25 |
| 1 | 20.25 | 1.609 → 1.618 | +0.54% | 10 → 10 | 2 → 2 | 8.25 → 8.25 |
| 1 | 36.25 | 1.618 → 1.628 | +0.60% | 10 → 10 | 2 → 2 | 8.25 → 8.25 |
| 1 | 64.25 | 1.615 → 1.618 | +0.19% | 10 → 10 | 2 → 2 | 8.25 → 8.25 |
| 2 | 8.25 | 9.889 → 5.729 | -42.06% | 130 → 70 | 2 → 2 | 8.25 → 8.25 |
| 2 | 12.25 | 6.066 → 1.875 | -69.08% | 74 → 14 | 2 → 2 | 12.25 → 12.25 |
| 2 | 20.25 | 2.134 → 1.873 | -12.23% | 18 → 14 | 2 → 2 | 16.25 → 12.25 |
| 2 | 36.25 | 2.137 → 1.876 | -12.23% | 18 → 14 | 2 → 2 | 16.25 → 12.25 |
| 2 | 64.25 | 2.149 → 1.877 | -12.67% | 18 → 14 | 2 → 2 | 16.25 → 12.25 |
| 4 | 8.25 | 10.068 → 5.855 | -41.85% | 130 → 70 | 2 → 2 | 8.25 → 8.25 |
| 4 | 12.25 | 10.055 → 5.825 | -42.07% | 130 → 70 | 2 → 2 | 12.25 → 12.25 |
| 4 | 20.25 | 10.006 → 2.460 | -75.41% | 130 → 22 | 2 → 2 | 20.25 → 20.25 |
| 4 | 36.25 | 3.616 → 2.743 | -24.13% | 34 → 22 | 2 → 2 | 32.25 → 20.25 |
| 4 | 64.25 | 3.602 → 2.756 | -23.49% | 34 → 22 | 2 → 2 | 32.25 → 20.25 |
| 8 | 8.25 | 10.608 → 6.302 | -40.59% | 130 → 70 | 2 → 2 | 8.25 → 8.25 |
| 8 | 12.25 | 10.603 → 6.324 | -40.36% | 130 → 70 | 2 → 2 | 12.25 → 12.25 |
| 8 | 20.25 | 10.508 → 6.274 | -40.30% | 130 → 70 | 2 → 2 | 20.25 → 20.25 |
| 8 | 36.25 | 11.224 → 4.454 | -60.32% | 130 → 38 | 2 → 2 | 36.25 → 36.25 |
| 8 | 64.25 | 6.786 → 4.713 | -30.55% | 66 → 38 | 2 → 2 | 64.25 → 36.25 |

Four models fit at 20.25 MiB with sharing, eliminating repeated weight
uploads after the first round. Eight models need 36.25 MiB instead of
64.25 MiB. At the tightest budget only the common weight survives a model
switch. One model has no duplicate weight and takes 0.19–1.02% longer.
These gains depend on the fraction of shared weights and the access order.

The CUDA runtime test `shared_weights_cancel_after_submission_and_release_last_owner`
cancels after the second kernel submission, verifies a drain and reuse by
the original model, then counts live CUDA buffers after each release.
Compute Sanitizer memcheck reported zero errors on black.

## Critical path branch scheduling

On black (RTX 4070 Ti SUPER, i7-14700KF, CPU affinity 2), compare graph
order, the existing device-first branch scheduler and the opt-in
[critical-path scheduler](../../tensor-engine-runtime/docs/memory-management.md#critical-paths-at-fixed-placements).
Reuse the saved #81 calibration for scheduling only. Force the branch
reading H onto the CPU in every mode. The benchmark records every GPU
operation ID and checks identical placements and exact output equality.
The two prefetch options are off. Each call starts with an empty session
cache and uses the same output memory. Timing includes planning, transfers,
execution and export. Rotate the three modes, discard three warmup rounds
and report the median of 21 rounds per mode.

For rows M and matrix shape K×N, A = XW and B = Y + Y. X is M×K,
W is shared and Y and H are M×N. The five graphs exercise different edges.

- **fork** returns A, B and H + H.
- **join** returns (A + B) + (H + H).
- **cross** returns (A + H) + B, with a GPU to CPU to GPU round trip.
- **fanout** returns A, B, Y × Y elementwise and H + H.
- **chain** multiplies A by W three more times and returns that result,
  B and H + H. This requires K = N.

The selected order changed in 31 of 42 cases. Relative to the existing
scheduler, median time change across cases was +0.15%. The 4096-row
chain at 32 MiB saved 7.48%, with peak device storage rising by 1 MiB.
The 1024-row join at 32 MiB took 5.21% longer despite a predicted gain.
The estimates omit planning and assume isolated operation costs compose.
These data do not support enabling the policy by default.

Each triple below gives graph order / legacy / critical. A single counter
means all three matched. Change compares critical with legacy. Transfer
bytes, spills, reloads and eviction counts matched between those two
policies in every case. Peak is logical device memory including workspace.

| Graph | Rows × K × N | Budget MiB | Graph / legacy / critical µs | Change | H2D MiB | D2H MiB | Evictions | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 256×512×512 | 2 | 361.9 / 360.6 / 365.6 | +1.39% | 2 | 1 | 0 | 2 |
| fork | 256×512×512 | 2.5 | 362.1 / 361.0 / 359.5 | -0.43% | 2 | 1 | 0 | 2 / 2 / 2.5 |
| fork | 256×512×512 | 128 | 361.8 / 360.8 / 357.8 | -0.85% | 2 | 1 | 0 | 2 / 2 / 2.5 |
| fork | 1024×512×2048 | 24 | 3139.4 / 3199.1 / 3153.7 | -1.42% | 14 | 16 | 0 | 24 / 24 / 22 |
| fork | 1024×512×2048 | 32 | 3113.0 / 3099.6 / 3091.8 | -0.25% | 14 | 16 | 0 | 24 / 24 / 22 |
| fork | 1024×512×2048 | 128 | 3085.6 / 3083.9 / 3108.0 | +0.78% | 14 | 16 | 0 | 24 / 24 / 22 |
| fork | 4096×512×512 | 24 | 3363.5 / 3401.2 / 3380.1 | -0.62% | 17 | 16 | 0 | 24 |
| fork | 4096×512×512 | 32 | 3404.7 / 3462.3 / 3478.7 | +0.47% | 17 | 16 | 0 | 24 / 24 / 25 |
| fork | 4096×512×512 | 128 | 3373.0 / 3400.9 / 3382.1 | -0.55% | 17 | 16 | 0 | 24 / 24 / 25 |
| join | 256×512×512 | 2 | 322.9 / 327.9 / 332.5 | +1.41% | 2.5 | 0.5 | 0 | 2 |
| join | 256×512×512 | 2.5 | 320.3 / 326.3 / 330.8 | +1.38% | 2.5 | 0.5 | 0 | 2 / 2 / 2.5 |
| join | 256×512×512 | 128 | 318.7 / 320.0 / 317.6 | -0.75% | 2.5 | 0.5 | 0 | 2 / 2 / 2.5 |
| join | 1024×512×2048 | 24 | 2973.2 / 2977.9 / 3132.9 | +5.20% | 22 | 8 | 0 | 24 |
| join | 1024×512×2048 | 32 | 2953.2 / 2951.7 / 3105.4 | +5.21% | 22 | 8 | 0 | 24 |
| join | 1024×512×2048 | 128 | 2981.4 / 2970.9 / 3107.9 | +4.61% | 22 | 8 | 0 | 24 |
| join | 4096×512×512 | 24 | 3255.0 / 3242.9 / 3230.3 | -0.39% | 25 | 8 | 0 | 24 |
| join | 4096×512×512 | 32 | 3250.7 / 3234.5 / 3222.9 | -0.36% | 25 | 8 | 0 | 24 / 24 / 25 |
| join | 4096×512×512 | 128 | 3337.9 / 3339.3 / 3339.7 | +0.01% | 25 | 8 | 0 | 24 / 24 / 25 |
| cross | 256×512×512 | 2 | 386.8 / 382.7 / 392.0 | +2.42% | 2.5 | 1 | 0 | 2 |
| cross | 256×512×512 | 2.5 | 381.2 / 377.9 / 386.3 | +2.23% | 2.5 | 1 | 0 | 2 |
| cross | 256×512×512 | 128 | 378.4 / 378.5 / 382.0 | +0.92% | 2.5 | 1 | 0 | 2 |
| cross | 1024×512×2048 | 24 | 7133.9 / 7082.5 / 7112.7 | +0.43% | 22 | 16 | 0 | 24 |
| cross | 1024×512×2048 | 32 | 7118.7 / 7159.6 / 7122.0 | -0.52% | 22 | 16 | 0 | 24 |
| cross | 1024×512×2048 | 128 | 7128.7 / 7147.2 / 7108.0 | -0.55% | 22 | 16 | 0 | 24 |
| cross | 4096×512×512 | 24 | 7823.1 / 7823.2 / 7832.6 | +0.12% | 25 | 16 | 0 | 24 |
| cross | 4096×512×512 | 32 | 7846.4 / 7796.6 / 7848.5 | +0.67% | 25 | 16 | 0 | 24 |
| cross | 4096×512×512 | 128 | 7758.1 / 7738.7 / 7753.1 | +0.19% | 25 | 16 | 0 | 24 |
| fanout | 256×512×512 | 2 | 365.3 / 365.0 / 371.0 | +1.65% | 2 | 1.5 | 0 | 2 |
| fanout | 256×512×512 | 2.5 | 361.2 / 361.2 / 367.9 | +1.85% | 2 | 1.5 | 0 | 2 |
| fanout | 256×512×512 | 128 | 362.5 / 362.8 / 359.8 | -0.85% | 2 | 1.5 | 0 | 2 / 2 / 3 |
| fanout | 1024×512×2048 | 24 | 4932.9 / 4917.7 / 4963.9 | +0.94% | 14 | 24 | 1 | 24 |
| fanout | 1024×512×2048 | 32 | 3909.8 / 3907.3 / 3871.1 | -0.93% | 14 | 24 | 0 | 32 / 32 / 30 |
| fanout | 1024×512×2048 | 128 | 3871.9 / 3905.5 / 3897.3 | -0.21% | 14 | 24 | 0 | 32 / 32 / 30 |
| fanout | 4096×512×512 | 24 | 5184.3 / 5155.7 / 5182.8 | +0.53% | 17 | 24 | 1 | 24 |
| fanout | 4096×512×512 | 32 | 4152.8 / 4152.6 / 4165.3 | +0.31% | 17 | 24 | 0 | 32 |
| fanout | 4096×512×512 | 128 | 4193.0 / 4226.6 / 4180.6 | -1.09% | 17 | 24 | 0 | 32 / 32 / 33 |
| chain | 256×512×512 | 2 | 464.4 / 351.8 / 353.3 | +0.43% | 3 / 2 / 2 | 1 | 2 / 0 / 0 | 2 |
| chain | 256×512×512 | 2.5 | 337.2 / 352.9 / 345.5 | -2.12% | 2 | 1 | 0 | 2.5 / 2 / 2.5 |
| chain | 256×512×512 | 128 | 334.5 / 334.4 / 343.0 | +2.58% | 2 | 1 | 0 | 2.5 |
| chain | 4096×512×512 | 24 | 4606.3 / 3612.8 / 3613.1 | +0.01% | 18 / 17 / 17 | 16 | 2 / 0 / 0 | 24 |
| chain | 4096×512×512 | 32 | 3334.0 / 3573.5 / 3306.1 | -7.48% | 17 | 16 | 0 | 25 / 24 / 25 |
| chain | 4096×512×512 | 128 | 3289.5 / 3296.0 / 3266.8 | -0.89% | 17 | 16 | 0 | 25 |

Run `python3 benchmarks/performance/critical_path.py` to verify the
[saved trials](history/critical-path/black.csv). To reproduce on black:

```sh
python3 benchmarks/performance/placement.py > calibration.txt
cargo build --release --locked -p tensor-engine-cuda --example critical_path
taskset -c 2 target/release/examples/critical_path < calibration.txt > critical.csv
python3 benchmarks/performance/critical_path.py critical.csv
```

## Host input prefetch

On black (RTX 4070 Ti SUPER, driver 595.112.07, i7-14700KF), three
independent Float32 N×N matrix products feed two additions. Both modes use
the same CUDA graph order and branch scheduling with an empty weight cache
per call. The device persists across trials. Only the
[input prefetch limit](../../tensor-engine-runtime/docs/memory-management.md#prefetching-host-inputs)
changes, from zero to four matrices. Inputs change between pairs.
Each timed call includes planning, transfers and final synchronization.
The example alternates the run order, checks exact output equality, discards
three warmup pairs and reports the median of 21 pairs per budget.

Transfers, eviction counts, spills, reloads and peak logical device bytes
matched across modes in every trial. Early bytes are part of H2D. The
smallest budget leaves no room for an early copy in either shape.

| N | Budget MiB | Demand ms | Prefetch ms | Time change | H2D / D2H MiB | Early MiB | Evictions | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 12 | 5.010 | 5.000 | -0.20% | 36 / 16 | 0 | 6 | 12 |
| 1024 | 16 | 3.165 | 3.132 | -1.05% | 28 / 8 | 4 | 4 | 16 |
| 1024 | 20 | 2.344 | 2.312 | -1.38% | 24 / 4 | 12 | 2 | 20 |
| 1024 | 24 | 2.346 | 2.301 | -1.93% | 24 / 4 | 16 | 1 | 24 |
| 1024 | 28 | 2.342 | 2.293 | -2.08% | 24 / 4 | 16 | 0 | 28 |
| 2048 | 48 | 27.002 | 26.953 | -0.18% | 144 / 64 | 0 | 6 | 48 |
| 2048 | 64 | 13.115 | 13.215 | +0.76% | 112 / 32 | 16 | 4 | 64 |
| 2048 | 80 | 10.423 | 10.013 | -3.93% | 96 / 16 | 48 | 2 | 80 |
| 2048 | 96 | 10.255 | 9.366 | -8.67% | 96 / 16 | 64 | 1 | 96 |
| 2048 | 112 | 10.859 | 10.085 | -7.12% | 96 / 16 | 64 | 0 | 112 |

The largest reduction was 8.67% at 2048 and 96 MiB. At 64 MiB the same
shape took 0.76% longer. The experiment does not establish a benefit at
every budget. Zero-prefetch rows show timing variation and planning cost.

A separate Nsight Systems run includes warmups. The only kernels ran on
one compute stream. Summing intersections with the input stream gives
4.384 ms of overlap in 70.002 ms of 4 MiB copies and 69.814 ms in
309.665 ms of 16 MiB copies. These are device intervals, excluding host
staging. The host waits on the copy event before submitting the consumer.

Verify the [paired trials](history/input-prefetch/black.csv) and
[copy intervals](history/input-prefetch/dma.csv) by running the two Python
scripts below without arguments. To reproduce on a CUDA host:

```sh
cargo run --release --locked -p tensor-engine-cuda --example input_prefetch > inputs.csv
python3 benchmarks/performance/input_prefetch.py inputs.csv
nsys profile --trace=cuda --sample=none --cpuctxsw=none -o inputs target/release/examples/input_prefetch
nsys export --type sqlite -o inputs.sqlite inputs.nsys-rep
python3 benchmarks/performance/input_prefetch_dma.py inputs.sqlite dma.csv
```

## Whole-graph streaming

On black (RTX 4070 Ti SUPER, 16,376 MiB physical VRAM), compare
`DeviceSession::execute` with `execute_streaming` at the same device
budget. Both start with an empty session and pass one immutable weight
key. Each timed call includes planning, transfers, compute and host outputs.
Check every element against its exact integer-valued result.

- **fork** expands one scalar per logical row to N columns by matrix
  multiplication. Two branches double and square that intermediate.
  Return the sum of the joined vector and the sum of the original vector.
- **wide** uses one logical row. Multiply an M×1 input by a 1×N weight,
  then reduce the N columns. At M = 262,145 and N = 16,384 the single
  intermediate contains 4,294,983,680 Float32 elements (16,384.0625 MiB).
  Neither the inputs nor the reduced output approach VRAM capacity.

The small cases alternate order across four pairs. Report medians after
discarding the first pair. For the largest graph the whole execution
falls back to CPU and consumes over 16 GiB of host scratch. Run it once
at 256 MiB to limit system memory pressure. For streaming show medians
of three subsequent calls after one warmup at each budget. The 256 MiB
first call took 404.09 ms. The 1,024 MiB run has no paired whole sample.

Transfer counters include final exports. Peak GPU and host columns report
logical device storage including retained weights, and tracked host scratch,
respectively. They exclude caller buffers, driver pools, CUDA context,
host staging and library-private allocations. A zero host peak means no
tracked scratch. A zero GPU peak here indicates CPU fallback.

| Graph | Rows | M | N | Budget MiB | Mode | Tiles | ms | H2D KiB | D2H KiB | GPU MiB | Host MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fork | 4097 | 1 | 4096 | 32 | Whole | 1 | 95.59 | 0.00 | 0.00 | 0.000 | 256.062 |
| fork | 4097 | 1 | 4096 | 32 | Stream | 9 | 5.02 | 32.00 | 32.01 | 31.953 | 0.000 |
| fork | 4097 | 1 | 4096 | 128 | Whole | 1 | 140.64 | 131136.00 | 65584.01 | 64.047 | 256.062 |
| fork | 4097 | 1 | 4096 | 128 | Stream | 3 | 6.15 | 32.00 | 32.01 | 127.953 | 0.000 |
| fork | 8193 | 1 | 8192 | 32 | Whole | 1 | 590.64 | 0.00 | 0.00 | 0.000 | 1024.125 |
| fork | 8193 | 1 | 8192 | 32 | Stream | 33 | 21.34 | 64.00 | 64.01 | 31.906 | 0.000 |
| fork | 8193 | 1 | 8192 | 128 | Whole | 1 | 594.90 | 0.00 | 0.00 | 0.000 | 1024.125 |
| fork | 8193 | 1 | 8192 | 128 | Stream | 9 | 24.22 | 64.00 | 64.01 | 127.906 | 0.000 |
| wide | 1 | 16385 | 4096 | 32 | Whole | 1 | 153.16 | 0.00 | 0.00 | 0.000 | 256.031 |
| wide | 1 | 16385 | 4096 | 32 | Stream | 9 | 5.49 | 80.00 | 64.00 | 31.992 | 0.000 |
| wide | 1 | 16385 | 4096 | 128 | Whole | 1 | 152.57 | 0.00 | 0.00 | 0.000 | 256.031 |
| wide | 1 | 16385 | 4096 | 128 | Stream | 3 | 6.13 | 80.00 | 64.00 | 128.000 | 0.000 |
| wide | 1 | 262145 | 16384 | 256 | Whole | 1 | 9034.69 | 0.00 | 0.00 | 0.000 | 16384.125 |
| wide | 1 | 262145 | 16384 | 256 | Stream | 65 | 355.36 | 1088.00 | 1024.00 | 255.953 | 0.000 |
| wide | 1 | 262145 | 16384 | 1024 | Stream | 17 | 346.66 | 1088.00 | 1024.00 | 1024.000 | 0.000 |

The wide case at 256 MiB takes 355.36 ms across 65 tiles, compared with
9,034.69 ms for the single CPU fallback. H2D consists of the input and
one shared weight upload. D2H contains only the reduced result. The speed
ratio reflects a change of execution device and the avoidance of a full
host intermediate. It does not estimate a kernel speedup. In the 4,097-row
fork at 128 MiB, whole execution uses both devices and transfers over
192 MiB. Streaming keeps both branches on the GPU with about 64 KiB
of total transfers.

Replay the archive with `python3 -B benchmarks/performance/graph_stream.py`.
To collect new timings on Linux with CUDA, ensure the host has at least
19 GiB available before running the large baseline.

```sh
out=$(mktemp -d)
cargo build --release --locked -p tensor-engine-cuda --example graph_stream
bin=target/release/examples/graph_stream
"$bin" > "$out/small.csv"
"$bin" --large > "$out/wide.csv"
nice -n 10 "$bin" --large --baseline > "$out/base.csv"
python3 -B benchmarks/performance/graph_stream.py "$out"
```

## Cross-tile reductions and softmax

On black (RTX 4070 Ti SUPER, 16,376 MiB), compare whole execution with
`execute_streaming`. Both start with empty sessions. The old planner
cannot split either graph across its reduction domain and executes the
whole operation on CPU under these budgets.

- **sum** multiplies an M×1 column by a shared 1×N vector of ones and
  sums the M rows into N outputs. The input cycles through values 1–4 in the
  input column. The table counts elements of the matrix product.
  Streaming uploads the column and one copy of the shared vector,
  then downloads N partial sums per tile.
- **softmax** normalizes one vector of M×N logits. Values are zero except
  for 40, 41 and 42 at the beginning, middle and end. Check every
  probability against a Float64 formula and check total probability.
  This sparse pattern lets Linux use shared zero pages for much of the
  input. The full output is resident on the host. Pre-fill outputs before
  timing each mode. The maximum relative error was below 1e-6.

The smaller cases use (M, N) of (4,097, 4,096) and (16,385, 4,096).
Alternate four pairs and report median time after dropping the first
pair. For (262,145, 16,384), the matrix or vector spans 16,384.0625 MiB,
exceeding physical VRAM. Run each large case once, whole first at
256 MiB and streaming at both budgets. No second whole measurement was
taken at 1,024 MiB. Large timing ratios are single observations.

Timing includes planning, transfers and host merging. GPU peaks are
logical runtime allocations including retained weights. Host scratch
counts tracked temporary buffers and summary storage. Both columns
exclude caller inputs and outputs, allocator pools and driver resources.
A zero GPU peak means CPU fallback. H2D and D2H are logical payloads
including exports. The softmax return payload adds two floats per tile.

| Op | Elements | Budget MiB | Mode | Tiles | ms | H2D MiB | D2H MiB | GPU MiB | Host scratch MiB |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| softmax | 16,781,312 | 16 | Whole | 1 | 9.469 | 0.000 | 0.000 | 0.000 | 0.000 |
| softmax | 16,781,312 | 16 | Stream | 9 | 23.451 | 64.016 | 64.016 | 16.000 | 8.000 |
| softmax | 16,781,312 | 32 | Whole | 1 | 9.491 | 0.000 | 0.000 | 0.000 | 0.000 |
| softmax | 16,781,312 | 32 | Stream | 5 | 24.261 | 64.016 | 64.016 | 32.000 | 16.000 |
| softmax | 67,112,960 | 16 | Whole | 1 | 39.692 | 0.000 | 0.000 | 0.000 | 0.000 |
| softmax | 67,112,960 | 16 | Stream | 33 | 95.566 | 256.016 | 256.016 | 16.000 | 8.000 |
| softmax | 67,112,960 | 32 | Whole | 1 | 39.570 | 0.000 | 0.000 | 0.000 | 0.000 |
| softmax | 67,112,960 | 32 | Stream | 17 | 98.054 | 256.016 | 256.016 | 32.000 | 16.000 |
| softmax | 4,294,983,680 | 256 | Whole | 1 | 3953.218 | 0.000 | 0.000 | 0.000 | 0.000 |
| softmax | 4,294,983,680 | 256 | Stream | 129 | 10864.027 | 16384.062 | 16384.063 | 256.000 | 128.001 |
| softmax | 4,294,983,680 | 1024 | Stream | 33 | 11075.378 | 16384.062 | 16384.063 | 1024.000 | 512.000 |
| sum | 16,781,312 | 16 | Whole | 1 | 19.169 | 0.000 | 0.000 | 0.000 | 64.031 |
| sum | 16,781,312 | 16 | Stream | 5 | 0.243 | 0.031 | 0.078 | 16.000 | 0.047 |
| sum | 16,781,312 | 32 | Whole | 1 | 19.340 | 0.000 | 0.000 | 0.000 | 64.031 |
| sum | 16,781,312 | 32 | Stream | 3 | 1.319 | 0.031 | 0.047 | 32.000 | 0.047 |
| sum | 67,112,960 | 16 | Whole | 1 | 79.271 | 0.000 | 0.000 | 0.000 | 256.031 |
| sum | 67,112,960 | 16 | Stream | 17 | 0.807 | 0.078 | 0.266 | 16.000 | 0.047 |
| sum | 67,112,960 | 32 | Whole | 1 | 78.925 | 0.000 | 0.000 | 0.000 | 256.031 |
| sum | 67,112,960 | 32 | Stream | 9 | 5.279 | 0.078 | 0.141 | 32.000 | 0.047 |
| sum | 4,294,983,680 | 256 | Whole | 1 | 5965.471 | 0.000 | 0.000 | 0.000 | 16384.125 |
| sum | 4,294,983,680 | 256 | Stream | 65 | 386.965 | 1.063 | 4.062 | 256.000 | 0.188 |
| sum | 4,294,983,680 | 1024 | Stream | 17 | 344.368 | 1.063 | 1.062 | 1024.000 | 0.188 |

At 256 MiB the large sum drops from 5.965 s to 0.387 s. Tiling keeps
the expanded matrix on device in pieces and avoids 16 GiB of CPU
scratch. Standalone softmax rises from 3.953 s to 10.864 s. Both the
input and output cross PCIe, and the host rescales the output. The
same direction holds for the smaller softmax cases. Use ordinary CPU
execution for this standalone host-to-host workload when latency is
the priority. These results do not measure a device-resident softmax.

Replay with `python3 -B benchmarks/performance/stream_reduce.py`. To
repeat on Linux with CUDA, allow at least 19 GiB available host RAM
before starting the large case.

```sh
out=$(mktemp -d)
cargo build --locked --release -p tensor-engine-cuda --example stream_reduce
bin=target/release/examples/stream_reduce
"$bin" > "$out/timings.csv"
nice -n 10 "$bin" --large > "$out/large.csv"
python3 -B benchmarks/performance/stream_reduce.py "$out"
```

## Interior reductions and softmax

The two graphs use the inputs from [cross-tile reductions and softmax](#cross-tile-reductions-and-softmax)
but have different consumers. Whole runs use ordinary execution, the
fallback for these graphs in #139. Stream includes graph specialization,
all passes, transfers, host merging and the final consumer. Both start
with empty sessions. Check each result against a Float64 formula.
The largest recorded relative error is below 1e-6.

- **sum** computes the square root of each column sum after an M×1 by
  1×N matrix product. Whole materializes the matrix and sums it on the
  host, then uses the GPU for the square root. Stream downloads one
  N-element partial per tile and uploads the merged result for square root.
- **softmax** returns the largest probability of one vector of M×N
  logits. The three nonzero values are 40, 41 and 42 at the beginning,
  middle and end. Whole uses the CPU for both operations. Stream reads
  the logits three times for the maximum, shifted sum and normalized
  maximum. Each tile returns one Float32 scalar.

On black (RTX 4070 Ti SUPER, 16,376 MiB VRAM), use M×N of 4,097×4,096
and 16,385×4,096 for the small cases. Alternate four pairs, discard
the first pair and take medians. The large case uses 262,145×16,384
elements (16,384.0625 MiB), exceeding physical VRAM. Record one call
per mode at 256 MiB, then one streaming call at 1,024 MiB. These large
observations do not measure run-to-run variation. The sparse host input
can use OS zero pages.

H2D and D2H include final exports. GPU peak and host scratch are logical
runtime counters. They exclude caller buffers, driver allocations,
library-private scratch and graph metadata. In particular the softmax
input remains host-backed. Tile counts include all passes.

| Op | Elements | Budget MiB | Mode | Tiles | ms | H2D MiB | D2H bytes | GPU MiB | Host scratch bytes |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| softmax | 16,781,312 | 16 | Whole | 1 | 28.257 | 0.000 | 0 | 0.000 | 67,125,248 |
| softmax | 16,781,312 | 16 | Stream | 23 | 19.182 | 192.047 | 92 | 16.000 | 32 |
| softmax | 16,781,312 | 32 | Whole | 1 | 28.315 | 0.000 | 0 | 0.000 | 67,125,248 |
| softmax | 16,781,312 | 32 | Stream | 13 | 26.498 | 192.047 | 52 | 32.000 | 32 |
| softmax | 67,112,960 | 16 | Whole | 1 | 121.925 | 0.000 | 0 | 0.000 | 268,451,840 |
| softmax | 67,112,960 | 16 | Stream | 83 | 74.549 | 768.047 | 332 | 16.000 | 32 |
| softmax | 67,112,960 | 32 | Whole | 1 | 120.835 | 0.000 | 0 | 0.000 | 268,451,840 |
| softmax | 67,112,960 | 32 | Stream | 43 | 103.024 | 768.047 | 172 | 32.000 | 32 |
| softmax | 4,294,983,680 | 256 | Whole | 1 | 8594.200 | 0.000 | 0 | 0.000 | 17,179,934,720 |
| softmax | 4,294,983,680 | 256 | Stream | 323 | 7610.441 | 49152.189 | 1,292 | 256.000 | 32 |
| softmax | 4,294,983,680 | 1024 | Stream | 83 | 7602.468 | 49152.188 | 332 | 1024.000 | 32 |
| sum | 16,781,312 | 16 | Whole | 1 | 20.062 | 0.016 | 16,384 | 0.031 | 67,141,632 |
| sum | 16,781,312 | 16 | Stream | 6 | 0.291 | 0.047 | 98,304 | 16.000 | 65,536 |
| sum | 16,781,312 | 32 | Whole | 1 | 20.376 | 0.016 | 16,384 | 0.031 | 67,141,632 |
| sum | 16,781,312 | 32 | Stream | 4 | 1.312 | 0.047 | 65,536 | 32.000 | 65,536 |
| sum | 67,112,960 | 16 | Whole | 1 | 88.612 | 0.016 | 16,384 | 0.031 | 268,468,224 |
| sum | 67,112,960 | 16 | Stream | 18 | 0.840 | 0.094 | 294,912 | 16.000 | 65,536 |
| sum | 67,112,960 | 32 | Whole | 1 | 88.540 | 0.016 | 16,384 | 0.031 | 268,468,224 |
| sum | 67,112,960 | 32 | Stream | 10 | 5.316 | 0.094 | 163,840 | 32.000 | 65,536 |
| sum | 4,294,983,680 | 256 | Whole | 1 | 5130.435 | 0.062 | 65,536 | 0.125 | 17,180,000,256 |
| sum | 4,294,983,680 | 256 | Stream | 66 | 382.078 | 1.125 | 4,325,376 | 256.000 | 262,144 |
| sum | 4,294,983,680 | 1024 | Stream | 18 | 344.418 | 1.125 | 1,179,648 | 1024.000 | 262,144 |

At 256 MiB, executing the large sum graph in stages cuts time from
5.130 s to 0.382 s and tracked host scratch from 16 GiB to 256 KiB.
The large softmax graph takes 7.610 s versus 8.594 s. Its intermediate
probabilities stay within each tile, reducing host scratch to 32 bytes
at the cost of 48 GiB of uploads. The standalone softmax in #139
returns every probability, so its timing is not a baseline for this graph.

Replay with `python3 -B benchmarks/performance/stream_reduce.py --stages`.
For a new run allow at least 19 GiB available host memory for the
large whole-graph baseline.

```sh
out=$(mktemp -d)
cargo build --release --locked -p tensor-engine-cuda --example stream_stages
bin=target/release/examples/stream_stages
"$bin" > "$out/small.csv"
nice -n 10 "$bin" --large > "$out/large.csv"
python3 -B benchmarks/performance/stream_reduce.py --stages "$out"
```

## Streaming shared weights along K

On black (RTX 4070 Ti SUPER, 16,376 MiB), compare the existing M/N
planner with CUDA tile pipelining (mode 0) against K tiling with cuBLAS
accumulation (mode 1). Both use the same binary, host-backed Float32
inputs, no calibration and a complete host output. Times cover
`DeviceSession::execute`, including planning, packing, transfers and
synchronization. Device creation, input generation and verification are
outside the clock. Memory and traffic are in MiB. Peak is the runtime's
logical live device storage, excluding driver pools, CUDA context,
pinned staging and caller RAM. Both modes transferred the same bytes.

| M × K × N | Budget | M/N ms | K ms | Time change | H2D / D2H | Peak M/N / K |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 65537 × 257 | 4 | 12.718 | 5.614 | -55.86% | 64.501 / 0.001 | 3.750 / 4.000 |
| 1 × 65537 × 257 | 16 | 9.983 | 4.689 | -53.03% | 64.501 / 0.001 | 15.750 / 15.999 |
| 8 × 8193 × 1024 | 4 | 3.757 | 2.724 | -27.50% | 32.254 / 0.031 | 3.973 / 4.000 |
| 8 × 8193 × 1024 | 16 | 3.663 | 2.340 | -36.11% | 32.254 / 0.031 | 15.986 / 15.999 |
| 128 × 4097 × 2048 | 4 | 4.010 | 3.371 | -15.93% | 34.008 / 1.000 | 3.999 / 3.997 |
| 128 × 4097 × 2048 | 16 | 3.631 | 2.874 | -20.84% | 34.008 / 1.000 | 15.990 / 16.000 |
| 4 × 65537 × 65536 | 512 | 1714.742 | 1406.554 | -17.97% | 16385.250 / 1.000 | 511.789 / 511.781 |
| 4 × 65537 × 65536 | 1024 | 1705.128 | 1417.070 | -16.89% | 16385.250 / 1.000 | 1023.828 / 1023.812 |

The 65,537 × 65,536 matrix alone occupies 16,384.25 MiB and has more
than 2³² elements. Both paths upload it once per call. K panels read
contiguous weight rows directly and retain the accumulator between
calls to GEMM. M/N tiling packs column strips on the host. The measurements
compare the two complete paths and do not isolate packing time.
Neither path needs to download intermediate partials on this GPU.

[Small samples](history/stream-weights/small.csv) alternate order for
seven pairs per condition. Report the median after dropping the first
pair. [Large samples](history/stream-weights/large.csv) include both
pairs in opposite orders, so the median averages two observations.
Treat these as directional results. Each run checks every output against
an integer dot product using periodic columns, including tail panels.
Replay with `python3 benchmarks/performance/stream_weights.py`.

For a fresh comparison, allow at least 19 GiB of available host RAM for
the large input. The dense matrix is materialized on the host.

```sh
out=$(mktemp -d)
cargo build --release --locked -p tensor-engine-cuda --example stream_weights
bin=target/release/examples/stream_weights
"$bin" > "$out/small.csv"
nice -n 10 "$bin" --large > "$out/large.csv"
python3 benchmarks/performance/stream_weights.py "$out"
```

## Overlapping K panel transfers

Compare opt-in double buffering on black with the [saved synchronous
K results](history/stream-weights/small.csv) and [oversized
samples](history/stream-weights/large.csv) from #141. The RTX 4070 Ti
SUPER has 16,376 MiB of physical memory. The largest weight alone
occupies 16,384.25 MiB of host RAM. Times include staging, transfers,
computation and synchronization. Each small median uses six calls after
one warmup. Both large calls count, including initial pinned allocation.
Separate runs can differ in system load. All outputs matched the same
integer oracle.

Traffic, budget and logical device peak are in MiB. Both paths upload
X and W once and return one output. Peak excludes driver pools, context
and host staging. W overlap divides concurrent kernel and weight DMA
time by weight DMA time. Kernel overlap divides the same intersection
by kernel time. Both were zero on the synchronous path. Each rate uses
one separate Nsight Systems capture per condition and mode, including
startup. The earlier CSV files did not record overlap.

| M × K × N | Budget | #141 ms | Pipeline ms | Change | H2D / D2H | Peak sync / pipe | W overlap | Kernel overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 × 65537 × 257 | 4 | 5.614 | 6.215 | +10.69% | 64.501 / 0.001 | 4.000 / 3.999 | 2.99% | 95.10% |
| 1 × 65537 × 257 | 16 | 4.689 | 6.066 | +29.39% | 64.501 / 0.001 | 15.999 / 15.998 | 1.83% | 97.17% |
| 8 × 8193 × 1024 | 4 | 2.724 | 2.862 | +5.07% | 32.254 / 0.031 | 4.000 / 4.000 | 3.49% | 90.80% |
| 8 × 8193 × 1024 | 16 | 2.340 | 3.102 | +32.54% | 32.254 / 0.031 | 15.999 / 15.999 | 2.88% | 93.02% |
| 128 × 4097 × 2048 | 4 | 3.371 | 3.220 | -4.49% | 34.008 / 1.000 | 3.997 / 3.988 | 7.22% | 91.46% |
| 128 × 4097 × 2048 | 16 | 2.874 | 3.382 | +17.68% | 34.008 / 1.000 | 16.000 / 15.991 | 4.44% | 86.51% |
| 4 × 65537 × 65536 | 512 | 1406.554 | 1177.620 | -16.28% | 16385.250 / 1.000 | 511.781 / 511.531 | 2.65% | 98.24% |
| 4 × 65537 × 65536 | 1024 | 1417.070 | 1261.117 | -11.01% | 16385.250 / 1.000 | 1023.812 / 1023.562 | 2.52% | 96.87% |

The two largest cases improved by 11–16%. Almost all kernel time
coincided with copies, yet only 2.5–2.7% of weight transfer time
coincided with kernels. Overlap alone cannot explain the time savings.
The pipeline also changes host staging, device allocation reuse and
submission ordering. Five of six smaller cases slowed down. Packing
into pinned slots and issuing more GEMMs add work even when they
overlap. Keep synchronous K tiling as the default.

Replay [saved samples and CUDA activity](history/k-panel-pipeline/small.csv)
with `python3 -B benchmarks/performance/k_pipeline.py`. The compressed
traces contain start and end nanoseconds, activity kind (0 kernel, 1 H2D,
2 D2H), bytes and stream ID. The report checks copy totals and identifies
W copies by submission order for these single-output-tile cases.

To collect fresh data on Linux with cuBLAS, Nsight Systems and at
least 19 GiB available host memory, run the following from the root.

```bash
set -e
out=$(mktemp -d)
cargo build --release --locked -p tensor-engine-cuda --example stream_weights
bin=target/release/examples/stream_weights
for size in small large; do
    args=()
    if [[ $size == large ]]; then args+=(--large); fi
    nice -n 10 "$bin" "${args[@]}" --pipeline > "$out/$size.csv"
    for mode in sync async; do
        flags=(--trace)
        if [[ $mode == async ]]; then flags+=(--pipeline); fi
        nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
            -o "$out/$size-$mode" "$bin" "${args[@]}" "${flags[@]}"
    done
done
python3 -B benchmarks/performance/k_pipeline.py "$out"
```

## Automatic K panel scheduling

On black, the runtime chose between the two K schedules using
[independent calibration](history/k-panel-cost/calibration.csv). Only
the automatic path was timed and traced again. The synchronous and
double-buffered references use the stored #141 and #142 samples and
the paired Nsight Systems activity from #142. Neither reference time
enters the model.

Time and peak columns list **#141 / #142 / automatic**. Deltas compare
automatic time to each saved time. Overlap columns list **#142 / automatic**.
The #141 path had zero overlap. W overlap and kernel overlap divide the
intersection of weight DMA and kernels by their respective active durations.
H2D and D2H bytes were identical across all paths. Traffic, logical GPU
peak and budget use MiB. Peak excludes host staging and CUDA driver pools.

| M × K × N | Budget | Auto | Time ms | vs #141 / #142 | H2D / D2H | Peak | W overlap | Kernel overlap |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 × 65537 × 257 | 4 | sync | 5.614 / 6.215 / 5.517 | -1.73% / -11.22% | 64.501 / 0.001 | 4.000 / 3.999 / 4.000 | 2.99% / 0.00% | 95.10% / 0.00% |
| 1 × 65537 × 257 | 16 | sync | 4.689 / 6.066 / 4.679 | -0.20% / -22.87% | 64.501 / 0.001 | 15.999 / 15.998 / 15.999 | 1.83% / 0.00% | 97.17% / 0.00% |
| 8 × 8193 × 1024 | 4 | sync | 2.724 / 2.862 / 2.667 | -2.11% / -6.84% | 32.254 / 0.031 | 4.000 / 4.000 / 4.000 | 3.49% / 0.00% | 90.80% / 0.00% |
| 8 × 8193 × 1024 | 16 | sync | 2.340 / 3.102 / 2.273 | -2.86% / -26.71% | 32.254 / 0.031 | 15.999 / 15.999 / 15.999 | 2.88% / 0.00% | 93.02% / 0.00% |
| 128 × 4097 × 2048 | 4 | async | 3.371 / 3.220 / 3.240 | -3.90% / +0.62% | 34.008 / 1.000 | 3.997 / 3.988 / 3.988 | 7.22% / 7.18% | 91.46% / 91.48% |
| 128 × 4097 × 2048 | 16 | sync | 2.874 / 3.382 / 2.795 | -2.77% / -17.37% | 34.008 / 1.000 | 16.000 / 15.991 / 16.000 | 4.44% / 0.00% | 86.51% / 0.00% |
| 4 × 65537 × 65536 | 512 | async | 1406.554 / 1177.620 / 1172.939 | -16.61% / -0.40% | 16385.250 / 1.000 | 511.781 / 511.531 / 511.531 | 2.65% / 2.64% | 98.24% / 98.24% |
| 4 × 65537 × 65536 | 1024 | async | 1417.070 / 1261.117 / 1261.304 | -10.99% / +0.01% | 16385.250 / 1.000 | 1023.812 / 1023.562 / 1023.562 | 2.52% / 2.52% | 96.87% / 96.87% |

The model selected the faster historical path in all eight cases,
including different schedules at 4 and 16 MiB for the same 128-row
input. This is one device and a small set of shapes. Small timings
are medians of six calls after one warmup. Each large timing averages
two calls including cold allocation. Treat small differences between
runs of the same path as inconclusive. Each overlap rate uses one
separate profiled call per shape and budget. The 16,384.25 MiB weight
exceeds the 16,376 MiB of VRAM on black.

The probe measures nine samples after three warmups at each size.
Synchronous uploads include allocation and a fence after release.
Pinned transfers alternate slots, with and without concurrent staging.
The median completed 1 × 1 GEMM took 6,289 ns, including submission
and synchronization. The 1,024³ resident product took 87,176 ns.
The [runtime guide](../../tensor-engine-runtime/docs/memory-management.md#automatic-k-panel-selection)
describes the warm cost comparison and its limitations.

Replay the [small](history/k-panel-cost/small.csv) and
[large](history/k-panel-cost/large.csv) measurements and compressed
Nsight intervals with `python3 -B benchmarks/performance/k_panel_cost.py`.
Mode 1 records synchronous execution and mode 2 records actual double
buffering. Recalibrate per machine. For a fresh run on Linux allow
at least 19 GiB available host RAM for the large product.

```bash
set -e
out=$(mktemp -d)
cargo build --release --locked -p tensor-engine-cuda --example k_calibration --example stream_weights
target/release/examples/k_calibration > "$out/calibration.csv"
bin=target/release/examples/stream_weights
for size in small large; do
    args=("--auto=$out/calibration.csv")
    if [[ $size == large ]]; then args+=(--large); fi
    nice -n 10 "$bin" "${args[@]}" > "$out/$size.csv"
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
        -o "$out/$size-auto" "$bin" --trace "${args[@]}"
done
python3 -B benchmarks/performance/k_panel_cost.py "$out"
```

## Pinned memory and concurrent K panels

On black, compare the warm-only cost model from #143 with a model
that charges for missing pinned slots and concurrent transfers.
Both use the [same single-session calibration](history/k-panel-cost/calibration.csv).
New probes measure [allocation and initialization](history/k-panel-pressure/allocation.csv)
and [two concurrent sessions](history/k-panel-pressure/pair.csv).
The median for one 256 MiB allocation was 57.55 ms. For 512 MiB it
was 111.09 ms. Each allocation sample excludes freeing the buffer.
The concurrent probe starts both workers together for each measured
copy and averages their respective quartiles. See the
[runtime guide](../../tensor-engine-runtime/docs/memory-management.md#pinned-capacity-and-concurrent-transfers)
for the selection rule.

Single-session references use the saved #143 CSVs and traces. #143
only profiled the first call, so its repeat overlap is unknown.
No paired results were saved in #143. The paired control uses the
same binary with only the #143 calibration, disabling the new charges.
Workers share a read-only weight and a cost model. Each has a separate
CUDA stream, device instance, pinned cache and GPU budget. Start and
end barriers are outside the measured interval. Every output element
is checked against the same integer reference.

Time and GPU peak show old / new per session. Time is median latency
and peak is maximum logical live device storage. All sizes are in MiB.
H2D / D2H traffic is identical in both versions. Pinned is the maximum
new retained host capacity after a call, separate from GPU peak and the
caller-owned weight. S means synchronous and A means asynchronous.
A/S indicates that different workers used different schedules.

For small cases repeat latency covers calls 2–7. The oversized weight
occupies 16,384.25 MiB against 16,376 MiB physical VRAM. Its repeat is
call 2. The paired 1 GiB case shows four individual calls to expose
deferred allocation. Nsight Systems captures run separately. The two
overlap percentages are the intersection divided by weight DMA duration
and by kernel duration, respectively. Match activities to the submitting
thread before intersecting intervals. Report the median across workers
for each traced call. Small repeat traces cover call 2 only. Scheduling
order can differ between timing and tracing.

If a separate trace used a different mix of modes, the trace modes
appear in parentheses. Repeat means the same session was called again.
A worker can still allocate its first pinned slots on that call.

### 1 concurrent session

| M×K×N | Budget | Call | Mode | Time ms | Change | H2D / D2H | GPU peak | Pinned | Old overlap % | New overlap % |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1×65537×257 | 4 | first | S | 33.643 / 33.671 | +0.08% | 64.501 / 0.001 | 4.000 / 4.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 1×65537×257 | 4 | repeat | S | 5.517 / 5.548 | +0.56% | 64.501 / 0.001 | 4.000 / 4.000 | 0.000 | — | 0.00 / 0.00 |
| 1×65537×257 | 16 | first | S | 4.806 / 4.769 | -0.78% | 64.501 / 0.001 | 15.999 / 15.999 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 1×65537×257 | 16 | repeat | S | 4.679 / 4.696 | +0.37% | 64.501 / 0.001 | 15.999 / 15.999 | 0.000 | — | 0.00 / 0.00 |
| 8×8193×1024 | 4 | first | S | 4.564 / 4.622 | +1.28% | 32.254 / 0.031 | 4.000 / 4.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 8×8193×1024 | 4 | repeat | S | 2.667 / 2.659 | -0.27% | 32.254 / 0.031 | 4.000 / 4.000 | 0.000 | — | 0.00 / 0.00 |
| 8×8193×1024 | 16 | first | S | 2.397 / 2.416 | +0.82% | 32.254 / 0.031 | 15.999 / 15.999 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 8×8193×1024 | 16 | repeat | S | 2.273 / 2.284 | +0.48% | 32.254 / 0.031 | 15.999 / 15.999 | 0.000 | — | 0.00 / 0.00 |
| 128×4097×2048 | 4 | first | S | 6.376 / 6.036 | -5.33% | 34.008 / 1.000 | 3.988 / 3.997 | 0.000 | 7.18 / 91.48 | 0.00 / 0.00 |
| 128×4097×2048 | 4 | repeat | S | 3.240 / 3.380 | +4.33% | 34.008 / 1.000 | 3.988 / 3.997 | 0.000 | — | 0.00 / 0.00 |
| 128×4097×2048 | 16 | first | S | 3.735 / 3.679 | -1.50% | 34.008 / 1.000 | 16.000 / 16.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 128×4097×2048 | 16 | repeat | S | 2.795 / 2.795 | +0.02% | 34.008 / 1.000 | 16.000 / 16.000 | 0.000 | — | 0.00 / 0.00 |
| 4×65537×65536 | 512 | first | A | 1241.070 / 1235.664 | -0.44% | 16385.250 / 1.000 | 511.531 / 511.531 | 510.531 | 2.64 / 98.24 | 2.64 / 98.24 |
| 4×65537×65536 | 512 | repeat | A | 1104.807 / 1109.804 | +0.45% | 16385.250 / 1.000 | 511.531 / 511.531 | 510.531 | — | 2.67 / 99.71 |
| 4×65537×65536 | 1024 | first | A | 1377.118 / 1357.779 | -1.40% | 16385.250 / 1.000 | 1023.562 / 1023.562 | 1022.562 | 2.52 / 96.87 | 2.51 / 96.87 |
| 4×65537×65536 | 1024 | repeat | A | 1145.489 / 1150.310 | +0.42% | 16385.250 / 1.000 | 1023.562 / 1023.562 | 1022.562 | — | 2.59 / 99.85 |

### 2 concurrent sessions

| M×K×N | Budget | Call | Mode | Time ms | Change | H2D / D2H | GPU peak | Pinned | Old overlap % | New overlap % |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1×65537×257 | 4 | first | S | 39.935 / 37.683 | -5.64% | 64.501 / 0.001 | 4.000 / 4.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 1×65537×257 | 4 | repeat | S | 8.836 / 8.728 | -1.23% | 64.501 / 0.001 | 4.000 / 4.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 1×65537×257 | 16 | first | S | 12.017 / 14.178 | +17.98% | 64.501 / 0.001 | 15.999 / 15.999 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 1×65537×257 | 16 | repeat | S | 9.521 / 9.454 | -0.71% | 64.501 / 0.001 | 15.999 / 15.999 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 8×8193×1024 | 4 | first | S | 7.471 / 7.304 | -2.24% | 32.254 / 0.031 | 4.000 / 4.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 8×8193×1024 | 4 | repeat | S | 5.319 / 4.267 | -19.76% | 32.254 / 0.031 | 4.000 / 4.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 8×8193×1024 | 16 | first | S | 6.461 / 4.592 | -28.94% | 32.254 / 0.031 | 15.999 / 15.999 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 8×8193×1024 | 16 | repeat | S | 4.952 / 4.848 | -2.11% | 32.254 / 0.031 | 15.999 / 15.999 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 128×4097×2048 | 4 | first | S | 12.023 / 8.354 | -30.52% | 34.008 / 1.000 | 3.988 / 3.997 | 0.000 | 0.18 / 2.22 | 0.00 / 0.00 |
| 128×4097×2048 | 4 | repeat | S | 5.497 / 5.681 | +3.36% | 34.008 / 1.000 | 3.988 / 3.997 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 128×4097×2048 | 16 | first | S | 8.558 / 8.196 | -4.23% | 34.008 / 1.000 | 16.000 / 16.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 128×4097×2048 | 16 | repeat | S | 5.453 / 5.884 | +7.91% | 34.008 / 1.000 | 16.000 / 16.000 | 0.000 | 0.00 / 0.00 | 0.00 / 0.00 |
| 4×65537×65536 | 512 | first | A | 2416.771 / 2408.502 | -0.34% | 16385.250 / 1.000 | 511.531 / 511.531 | 510.531 | 0.03 / 1.13 | 0.02 / 0.82 |
| 4×65537×65536 | 512 | repeat | A | 2200.405 / 2199.306 | -0.05% | 16385.250 / 1.000 | 511.531 / 511.531 | 510.531 | 0.00 / 0.00 | 0.00 / 0.00 |
| 4×65537×65536 | 1024 | 1 | A/S | 2701.846 / 2401.322 | -11.12% | 16385.250 / 1.000 | 1023.562 / 1023.812 | 1022.562 | 0.04 / 1.59 | 1.21 / 49.92 |
| 4×65537×65536 | 1024 | 2 | A/S | 2284.053 / 2237.538 | -2.04% | 16385.250 / 1.000 | 1023.562 / 1023.812 | 1022.562 | 0.00 / 0.00 | 1.16 / 49.13 |
| 4×65537×65536 | 1024 | 3 | A/S | 2281.877 / 2218.597 | -2.77% | 16385.250 / 1.000 | 1023.562 / 1023.812 | 1022.562 | 0.00 / 0.00 | 1.16 / 49.93 |
| 4×65537×65536 | 1024 | 4 | A | 2282.192 / 2468.090 | +8.15% | 16385.250 / 1.000 | 1023.562 / 1023.562 | 1022.562 | 0.00 / 0.00 | 0.06 / 2.47 |

At 1 GiB per session, mean latency over eight calls changed from 2387.492 to 2331.387 ms (-2.35%). The sum of the slower worker times across four rounds changed from 9586.323 to 10152.125 ms (+5.90%).

For the 128-row case at 4 MiB, the new model avoided pinned allocation.
First-call latency fell 5.33% alone and 30.52% in the pair, but repeat
latency rose 4.33% and 3.36% respectively. Changes with the same schedule
can be substantial in one-shot samples. For example both policies ran
synchronously for the paired single-row 16 MiB case, yet first latency
rose 17.98%. Treat these comparisons as observations on one host.

At 1 GiB per session the paired workers initially diverged. One worker
ran synchronously for three rounds. In round four it entered first,
saw no contention and allocated 1,022.56 MiB of pinned memory. The
other worker reused its existing slots. The per-call model can defer
setup and increase the time to finish a batch. The slower-worker sum
above approximates lockstep completion and excludes barrier overhead.

Replay [timings](history/k-panel-pressure/large-pair.csv),
[trace metadata](history/k-panel-pressure/large-pair-trace.csv) and
the compressed kernel and transfer intervals with
`python3 -B benchmarks/performance/k_pressure.py`. To repeat on black
with the same #143 calibration, use the following from the repository
root with at least 22 GiB available RAM, CUDA and Nsight Systems.

```bash
bash benchmarks/performance/run_k_pressure.sh "$(mktemp -d)/results"
```

## GPU query queue

The [runtime queue](../../tensor-engine-runtime/docs/memory-management.md#scheduling-concurrent-queries)
on black uses two independent CUDA streams, a shared 12 MiB budget,
6 MiB per query and up to 32 waiters. Each client issues one request
at a time. A request runs four consecutive dense Float32 products of
a 256 × 1,024 input and a shared 1,024 × 1,024 identity matrix. It uploads
5 MiB and downloads 1 MiB. The identity permits exact output verification.
Weights are uploaded per request. Device creation and host data generation
are outside the timed interval.

Each client warms up three times and measures 32 calls after a start
barrier. Throughput uses the span from first start through last return.
Latency includes admission, graph execution and host output. p95 and p99
use nearest ranks. Wait measures submission through device assignment.
Peak is the queue's aggregate logical live memory high-water mark, including
workspace. Reserved is the largest sum of simultaneous admission budgets.
Both exclude CUDA context, backend caches and driver pools.

| Clients | Queries/s | p50 ms | p95 ms | p99 ms | Wait p95 ms | Peak MiB | Reserved MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1586.9 | 0.627 | 0.650 | 0.653 | 0.000 | 6.0 | 6.0 |
| 2 | 1946.5 | 1.034 | 1.093 | 1.163 | 0.000 | 11.0 | 12.0 |
| 4 | 2153.4 | 1.826 | 2.018 | 2.218 | 1.065 | 11.0 | 12.0 |
| 8 | 2067.8 | 3.758 | 4.439 | 4.610 | 3.375 | 11.0 | 12.0 |
| 16 | 2065.2 | 7.619 | 9.219 | 10.920 | 8.124 | 11.0 | 12.0 |
| 32 | 2092.7 | 15.064 | 17.550 | 19.456 | 16.435 | 11.0 | 12.0 |

Cancellation through worker return took 51.88 µs at the median (49.36–57.99 µs). Maximum absolute change in CUDA free memory was 0 bytes.

At four clients throughput reached 2,153 queries/s. Further concurrency
mostly increased waiting. At 32 clients the queue held the logical peak
to 11 MiB with 12 MiB reserved. This is one workload and one run.

The separate cancellation test uses a single slot and a single waiter.
In all five trials the queue rejected a third request, removed the waiting
request before any submissions and cancelled a 1,024-operation graph
after one submission. The active query held 6 MiB when cancelled. After
draining, running and waiting counts, reservations and logical bytes were
zero. The CUDA free-memory reading matched the pre-query reading. Every
trial then completed a full-budget query and checked its output. The
cancellation time includes joining the active worker. A kernel already
in flight can extend this interval.

Replay [2,016 calls](history/query-queue/queries.csv) and
[five cancellation trials](history/query-queue/cancel.csv) with
`python3 -B benchmarks/performance/query_queue.py`. For a new run on
Linux with CUDA and cuBLAS use the following from the repository root.

```sh
out=$(mktemp -d)
cargo build --release --locked -p tensor-engine-cuda --example query_queue
bin=target/release/examples/query_queue
"$bin" --cancel > "$out/cancel.csv"
"$bin" > "$out/queries.csv"
python3 -B benchmarks/performance/query_queue.py "$out"
```

## Float64 graphs on CUDA

Run `cargo run --release --locked -p tensor-engine-cuda --example graph_f64`
on Linux with CUDA. [All 105 trials](history/float64/black.csv) ran on
black with an Intel Core i7-14700KF and a GeForce RTX 4070 Ti SUPER.
Times are medians in microseconds over seven calls after one warm-up.
Each call starts and ends on the host. CUDA uses `DeviceSession` without
cache keys. Replay uses `GraphPipeline::new_f64` with shared weights
uploaded during construction. Timings exclude graph construction and
capture and include per-row transfers. The warm-up checks device placement.

Each row is a vector of the given width. Map computes exp((x + 1e-13) × x).
Sum and softmax operate within each row. Matmul uses a square shared matrix
of the given width. Pipeline adds a scalar to that product and applies
softmax. Both GPU paths check every element against the CPU with absolute
error at most 1e-12 × (1 + |CPU|). The last column gives the largest
observed absolute error across both paths and all trials.

| Graph | Rows × width | CPU µs | CUDA µs | Replay µs | Max error |
|---|---:|---:|---:|---:|---:|
| map | 1 × 128 | 1.45 | 24.88 | 17.47 | 2.2e-16 |
| map | 64 × 256 | 50.03 | 55.24 | 40.25 | 2.2e-16 |
| map | 512 × 512 | 1395.70 | 388.47 | 527.97 | 2.2e-16 |
| sum | 1 × 128 | 0.40 | 12.67 | 17.53 | 5.6e-16 |
| sum | 64 × 256 | 1.50 | 25.08 | 35.32 | 8.9e-16 |
| sum | 512 × 512 | 25.77 | 161.75 | 272.99 | 1.7e-15 |
| softmax | 1 × 128 | 0.93 | 15.00 | 17.38 | 3.5e-18 |
| softmax | 64 × 256 | 53.27 | 45.03 | 40.78 | 2.6e-18 |
| softmax | 512 × 512 | 795.04 | 407.39 | 556.08 | 1.3e-18 |
| matmul | 1 × 128 | 1.41 | 28.55 | 17.39 | 7.2e-16 |
| matmul | 64 × 256 | 137.99 | 135.07 | 97.67 | 0 |
| matmul | 512 × 512 | 3434.11 | 977.81 | 960.81 | 0 |
| pipeline | 1 × 128 | 2.50 | 41.08 | 17.30 | 1e-17 |
| pipeline | 64 × 256 | 194.54 | 151.97 | 98.85 | 1.4e-17 |
| pipeline | 512 × 512 | 4819.35 | 1036.10 | 1021.68 | 5.2e-18 |

Replay was 4.72 times as fast as the CPU on the largest pipeline.
The CPU won all three sums and every single-row case. Replay also took
longer than eager CUDA on the largest map and softmax. These measurements
cover a single batch per call and do not measure overlap between batches.

## Streaming quantized weights

Compare the same host-backed graph on black before and after adding
[encoding-aware K tiling](../../tensor-engine-runtime/docs/memory-management.md#streaming-a-shared-matrix-along-k).
The CPU is an Intel Core i7-14700KF. The GeForce RTX 4070 Ti SUPER reports
16,376 MiB of physical VRAM. The 32,768 × 532,480 weights alone take
17.266 GiB in Q8_0 or 16.250 GiB in Int8. Both exceed physical VRAM in
their stored form. The driver materializes one complete weight in host RAM
at a time.

Both revisions enable K and M/N tiling with no calibration or cache keys.
In #152 (`5e2a62a`) the product runs on the CPU when the matrix exceeds
the budget. Those rows have zero device transfers and zero device peak.
The 32 MiB cases fit on the GPU in both revisions and exercise ordinary
placement. In particular, their Q8_0 results include the change to a warp
reading adjacent blocks of one column. The new tiled path remains opt-in.

Each time covers a synchronous `DeviceSession::execute` call including
planning, host packing, transfers and output assembly. It excludes data
generation, graph resolution and device creation. After one warm-up per
case, report the median of seven calls for small weights or three for
oversized weights. Runs used separate release binaries on a shared host,
without exclusive access. Treat small differences with caution.

All sizes below are MiB. Arrows show #152 → current, with a single number
when both are equal. The peak counts live device buffers and kernel
workspace charged by Tensor Engine. It excludes CUDA context, allocator
reserves and unrelated processes. [Raw trials](history/encoded-tiles/black.csv)
also include tracked host scratch, excluding inputs and outputs.

The oversized cases uploaded the physical weight once plus one copy of
the activations. CUDA returned only the finished output. With eight rows
the time fell by about 30% for Q8_0 and 76% for Int8. With four rows Q8_0
took 12% longer than CPU fallback. A larger budget did not consistently
improve performance. The one-row products at 1 and 4 MiB also favored the
CPU. The worst case went from 0.184 ms to 1.296 ms because the streamed
path transferred 8.531 MiB and launched multiple panels for a single row.
The planner minimizes data movement among tile plans. It does not predict
whether CPU fallback would finish sooner.

| Storage | M × K × N | Budget | #152 ms | Stream ms | Change | H2D | D2H | GPU peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | 1 × 8192 × 1024 | 1 | 0.184 | 1.296 | +603.19% | 0.000 → 8.531 | 0.000 → 0.004 | 0.000 → 0.572 |
| Q8_0 | 1 × 8192 × 1024 | 4 | 0.182 | 0.785 | +331.31% | 0.000 → 8.531 | 0.000 → 0.004 | 0.000 → 2.166 |
| Q8_0 | 1 × 8192 × 1024 | 32 | 0.723 | 0.605 | -16.25% | 8.531 | 0.004 | 8.544 |
| Q8_0 | 16 × 4096 × 4096 | 1 | 4.212 | 2.623 | -37.72% | 0.000 → 17.250 | 0.000 → 0.250 | 0.000 → 0.859 |
| Q8_0 | 16 × 4096 × 4096 | 4 | 4.229 | 1.939 | -54.16% | 0.000 → 17.250 | 0.000 → 0.250 | 0.000 → 2.477 |
| Q8_0 | 16 × 4096 × 4096 | 32 | 3.067 | 1.557 | -49.23% | 17.250 | 0.250 | 17.570 |
| Q8_0 | 128 × 8192 × 2048 | 1 | 31.939 | 11.195 | -64.95% | 0.000 → 25.000 | 0.000 → 1.000 | 0.000 → 0.766 |
| Q8_0 | 128 × 8192 × 2048 | 4 | 32.178 | 6.575 | -79.57% | 0.000 → 21.000 | 0.000 → 1.000 | 0.000 → 2.556 |
| Q8_0 | 128 × 8192 × 2048 | 32 | 15.838 | 4.484 | -71.69% | 21.000 | 1.000 | 23.125 |
| Int8 | 1 × 8192 × 1024 | 1 | 0.196 | 0.811 | +313.99% | 0.000 → 8.031 | 0.000 → 0.004 | 0.000 → 0.978 |
| Int8 | 1 × 8192 × 1024 | 4 | 0.195 | 0.634 | +225.38% | 0.000 → 8.031 | 0.000 → 0.004 | 0.000 → 3.993 |
| Int8 | 1 × 8192 × 1024 | 32 | 0.644 | 0.578 | -10.28% | 8.031 | 0.004 | 8.044 |
| Int8 | 16 × 4096 × 4096 | 1 | 5.921 | 1.856 | -68.66% | 0.000 → 16.250 | 0.000 → 0.250 | 0.000 → 0.888 |
| Int8 | 16 × 4096 × 4096 | 4 | 5.854 | 1.330 | -77.28% | 0.000 → 16.250 | 0.000 → 0.250 | 0.000 → 3.948 |
| Int8 | 16 × 4096 × 4096 | 32 | 1.313 | 1.201 | -8.56% | 16.250 | 0.250 | 16.570 |
| Int8 | 128 × 8192 × 2048 | 1 | 45.004 | 4.978 | -88.94% | 0.000 → 24.000 | 0.000 → 1.000 | 0.000 → 0.756 |
| Int8 | 128 × 8192 × 2048 | 4 | 44.530 | 2.363 | -94.69% | 0.000 → 20.000 | 0.000 → 1.000 | 0.000 → 2.568 |
| Int8 | 128 × 8192 × 2048 | 32 | 2.086 | 1.555 | -25.43% | 20.000 | 1.000 | 22.125 |
| Q8_0 | 4 × 32768 × 532480 | 256 | 1236.616 | 1379.968 | +11.59% | 0.000 → 17680.500 | 0.000 → 8.125 | 0.000 → 138.829 |
| Q8_0 | 4 × 32768 × 532480 | 1024 | 1230.153 | 1379.842 | +12.17% | 0.000 → 17680.500 | 0.000 → 8.125 | 0.000 → 553.395 |
| Int8 | 4 × 32768 × 532480 | 256 | 2596.153 | 1260.688 | -51.44% | 0.000 → 16640.500 | 0.000 → 8.125 | 0.000 → 251.884 |
| Int8 | 4 × 32768 × 532480 | 1024 | 2610.426 | 1498.335 | -42.60% | 0.000 → 16640.500 | 0.000 → 8.125 | 0.000 → 1015.664 |
| Q8_0 | 8 × 32768 × 532480 | 256 | 2206.616 | 1541.263 | -30.15% | 0.000 → 17681.000 | 0.000 → 16.250 | 0.000 → 139.533 |
| Q8_0 | 8 × 32768 × 532480 | 1024 | 2196.342 | 1542.409 | -29.77% | 0.000 → 17681.000 | 0.000 → 16.250 | 0.000 → 277.785 |
| Int8 | 8 × 32768 × 532480 | 256 | 5096.555 | 1210.043 | -76.26% | 0.000 → 16641.000 | 0.000 → 16.250 | 0.000 → 243.768 |
| Int8 | 8 × 32768 × 532480 | 1024 | 5107.527 | 1214.773 | -76.22% | 0.000 → 16641.000 | 0.000 → 16.250 | 0.000 → 520.039 |

### Reproduce the comparison

Copy `tensor-engine-cuda/examples/encoded_tiles.rs` into a checkout of
`5e2a62a`. Run the following commands in both trees, adding `--baseline`
after the argument separator only in the older tree. The flag identifies
the reference and checks its fallback behavior. The two large runs each
need about 21 GiB of available host memory.

```sh
cargo run --locked --release -p tensor-engine-cuda --example encoded_tiles --
cargo run --locked --release -p tensor-engine-cuda --example encoded_tiles -- --large
cargo run --locked --release -p tensor-engine-cuda --example encoded_tiles -- --large-eight
```

Combine standard output with one CSV header and run
`python3 benchmarks/performance/encoded_tiles.py path/to/combined.csv`.
Without an argument the script checks the saved measurements. Every
activation group reaches 127 and all Q8_0 scales equal one. This permits
an exact integer reference for all output elements across seven periodic
columns. The hardware tests also use fractional inputs, varying scales,
odd column counts and incomplete Int8 groups.

## Joint placement and fusion

On black (Core i7-14700KF, RTX 4070 Ti SUPER, driver 595.112.07),
the [joint planner](../../tensor-engine-runtime/docs/memory-management.md#joint-placement-and-fusion)
matched the exhaustive minimum **estimated** cost in all 81 cases.
Every bounded search finished without truncation. The oracle enumerated
placements and simulated each with the same costs and eviction policy.
It executed the winning plan. This establishes optimality for the priced
choices in graph order. Wall time can differ from the model.

Run the [example](../../tensor-engine-cuda/examples/joint.rs) on Linux.

```sh
cargo build --release --locked -p tensor-engine-cuda --example joint
target/release/examples/joint >black.csv 2>prices.csv
```

- [Results](history/joint/black.csv) include one row per shape, budget
  and mode. Transfer columns and peak are logical device bytes per call.
  Evictions include clean discards. CPU and GPU columns count operations
  after pruning. Fused operations are included in GPU. Empty fields
  indicate unavailable search statistics for the previous planner.
- [Prices](history/joint/prices.csv) use the byte count as index for
  copies and the graph value ID for compute and region decisions.
  Budget zero denotes calibration shared across budgets. Region flags
  record the earlier planner's preference before capacity checks.

The two Float32 projections share a shifted input and each apply bias
and square. Fork exports both projections. Join adds their softmaxes.
Export also returns the first projection and the shared input after
shifting. Each graph runs 8, 64 and 512 rows at K×N of 64×64, 128×512
and 512×128. One panel occupies 4 × (rows × K + K × N + N + rows × N)
bytes. All calls use unkeyed host inputs. Each output was compared
with CPU. Maximum absolute error was 7.46e-9 or less.

The previous planner uses 12 alternating pairs per region with earlier
choices fixed. Joint and exhaustive planning use medians from 15 samples
of synchronous compute and copies. Calibration and candidate discovery
are outside the timings. Planning is the median of seven preparations.
Execution uses the last prepared plan for three warmups and 21 timed
host-to-host calls. Each mode runs in a separate block in oracle, joint,
then previous order. Small differences may reflect timing noise.

| Budget | Median plan µs | Median execution µs | Paired change | Transfer MiB | Evictions | Mean peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Half panel | 1.72 → 15.61 | 161.10 → 131.41 | −15.39% | 5.93 → 1.50 | 4 → 1 | 162.70 → 56.89 |
| One panel | 1.52 → 34.44 | 127.11 → 116.86 | −30.12% | 25.91 → 19.99 | 35 → 10 | 533.45 → 454.37 |
| 128 MiB | 1.48 → 33.35 | 101.39 → 94.71 | −13.41% | 23.47 → 18.00 | 0 → 0 | 854.27 → 738.16 |
| All | 1.53 → 22.87 | 119.49 → 110.78 | −16.68% | 55.31 → 39.49 | 39 → 11 | 516.81 → 416.47 |

Arrows run from previous to joint. Paired change is the median percentage
across matched cases. Transfers and evictions sum one call per case.
The highest peak stayed at 4.25 MiB. Five individual peaks increased.
The joint planner selected CPU alone in 51 cases, mixed execution in 25
and GPU alone in five. Fourteen plans used fusion. Exhaustive preparation
took 82.92 µs at the median.

Prepared execution improved in 70 cases. The largest regression was
6.02% on the 64-row 512×128 join with 128 MiB. Moving eight operations
to CPU doubled downloads from 32 to 64 KiB. The remaining two operations
ran on GPU. Synchronous prices omit the benefit of asynchronous submission.
Adding the measured preparation cost once to N times each median execution
time gives 48 wins at N=1, 64 at N=10 and 70 at N=100. Joint preparation
remains opt-in.

## Streaming beyond host memory

On black, Linux reported 32,092,368 KiB of RAM (30.61 GiB). The RTX 4070
Ti SUPER had a 128 MiB logical device budget. The [host stream](../../tensor-engine-runtime/docs/memory-management.md#streaming-beyond-host-memory)
processed 33 GiB of generated Float32 input and checked every output
against an exact formula. The original `execute_streaming` API needs
contiguous host buffers for both input and output. These cases would
require over 66 GiB of host buffer space. We did not attempt the
full-buffer run at that size. No baseline time is extrapolated.

| 33 GiB input | Time | H2D | D2H | Host peak | GPU peak | Peak RSS | Tiles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent rows | 14.12 s | 33 GiB | 33 GiB | 64 MiB | 64 MiB | 393.10 MiB | 1,057 |
| Sum then add | 19.90 s | 66 GiB | 33 GiB | 96 MiB | 96 MiB | 424.93 MiB | 1,410 |

The independent graph adds each 4,096-element row to itself. The other
graph adds the sum of a single vector to every element. The first pass
merges partial sums. The second rereads the same source and applies the
summary. Alternating positive and negative integers cancel in pairs,
and the final unpaired value gives a sum of one.

### Direct comparison on smaller inputs

Each cell below gives a median over three fresh processes. Host and GPU
peaks count tensor bytes including input, output and tracked scratch.
Linux VmHWM includes the entire process, including CUDA initialization.
GPU figures exclude allocator pools and driver overhead. H2D and D2H
count logical transfers. All sizes below are MiB, rounded.

| Graph | Input | Host budget | Time ms | H2D | D2H | Host peak | GPU peak | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rows | 32 | Original | 29.56 | 32 | 32 | 64 | 64 | 391 |
| Rows | 32 | 12 | 16.44 | 32 | 32 | 8 | 8 | 374 |
| Rows | 32 | 96 | 35.33 | 32 | 32 | 64 | 64 | 393 |
| Rows | 256 | Original | 257.04 | 256 | 256 | 512 | 128 | 841 |
| Rows | 256 | 12 | 114.06 | 256 | 256 | 8 | 8 | 374 |
| Rows | 256 | 96 | 130.66 | 256 | 256 | 64 | 64 | 393 |
| Sum then add | 32 | Original | 31.09 | 32 | 32 | 64 | 64 | 391 |
| Sum then add | 32 | 12 | 24.82 | 64 | 32 | 12 | 12 | 374 |
| Sum then add | 32 | 96 | 50.68 | 64 | 32 | 64 | 64 | 393 |
| Sum then add | 256 | Original | 275.55 | 512 | 256 | 512 | 128 | 841 |
| Sum then add | 256 | 12 | 150.13 | 512 | 256 | 12 | 12 | 374 |
| Sum then add | 256 | 96 | 202.70 | 512 | 256 | 96 | 96 | 423 |

At 32 MiB the original sum graph fits on GPU in one pass. The conservative
host reservation for the stream includes possible CPU results. At 96 MiB
the extra tail element pushes that reservation above budget, triggering
two passes and a second upload. The 256 MiB sum requires two passes
under both policies. Timings include allocation, generation, execution
and verification. The generated source and validating sink exclude disk
I/O. Changes in elapsed time also reflect buffer reuse and CPU cache effects.

### Reproduction

Run [host-stream.sh](host-stream.sh) from the workspace root. Omit
`--large` to skip the two 33 GiB cases, which each ran once. The script
rotates the smaller policies between trials. CUDA setup precedes the timer.

```sh
benchmarks/performance/host-stream.sh --large > host-stream.csv
```

The [raw samples](history/host-stream/black.csv) record nanoseconds and
bytes. The input size column is nominal MiB. Rows adds one extra row
and Sum adds one extra element to exercise the tail. Host budget zero
identifies the original API. See the [generator and sink](../../tensor-engine-cuda/examples/host_stream.rs).

## Widened arithmetic

#167 checks [arithmetic precision](../../tensor-engine-core/docs/tensor-semantics.md#arithmetic-precision)
with the same 60 cases on both hosts. Each case runs on the CPU first
and then through a device session. The test checks the output type, exact
expected values and recorded execution device.

| Host | Native GPU cases | CPU fallback | Matched expected results |
| --- | ---: | ---: | ---: |
| black, CUDA | 60 | 0 | 60 |
| Mac, Metal | 56 | 4 Float64 | 60 |

The 48 integer cases include positive and negative saturation, broadcasting,
and signed dot products that cancel after a partial sum exceeds 128 bits.
The 12 floating cases include infinity on overflow and cancellation in
Float32 sums of lengths 3, 65, 513 and 8193. Exact agreement here does
not imply bitwise equality for arbitrary floating inputs. CUDA Compute
Sanitizer memcheck reported zero errors for the fixture.

Run the corresponding command on each host.

```sh
cargo test --locked -p tensor-engine-metal --test types widened_arithmetic
cargo test --locked --release -p tensor-engine-cuda --test types widened_arithmetic -- --ignored
```

## UInt8 inputs on CUDA

#168 compares the [same graph](../../docs/backends.md#uint8-inputs-on-cuda)
on black (RTX 4070 Ti SUPER) with explicit CUDA conversion and forced
fusion. The default fuses up to eight total rows. The tiled kernel saved
memory but lost time in 13 of 15 larger cases. The largest slowdown was
64 rows at K×N = 1024×1024, from 59.364 to 144.669 µs.

| Rows | Median time change across shapes | Range | Default |
| ---: | ---: | ---: | --- |
| 1 | −20.00% | −20.53% to −16.90% | Fused |
| 8 | −27.86% | −32.83% to −3.77% | Fused |
| 64 | +10.54% | −2.60% to +143.70% | Separate |
| 512 | +9.42% | +2.02% to +51.47% | Separate |
| 2048 | +3.98% | −7.55% to +32.73% | Separate |

Each of the five row counts ran with 64×64, 127×259, 512×128, 128×512
and 1024×1024 weights. Ten blocks alternated which mode ran first.
Each mode warmed a fresh session twice per block, checking placement
and fusion on the first call. Each shape uses the median of 50 timed
host calls per mode, including planning, UInt8 upload and Float32
download. Profiling was off for timing. The input data was deterministic.

For M rows both modes uploaded MK bytes and downloaded 4MN bytes per
timed call. The shared weights stayed resident. DeviceSession peak live
tensor bytes fell by 3MK in every case, since explicit execution releases
the byte input before the product. The largest relative saving was 57.14%
at 2048×512×128, from 5.25 to 2.25 MiB. These counters exclude driver
and allocator pools and do not measure internal GPU traffic.

The last result of each block was checked against explicit execution.
Eight shapes agreed exactly. Float32 accumulation order can vary.
The largest absolute difference was 0.003052 and the largest difference
divided by max(1, abs(reference)) was 0.000750 rounded up. All passed
the bound 0.05 + 0.00001 × abs(reference). Separate CUDA tests check
exact integer-valued products against CPU results, including tails,
broadcast inputs, a second consumer and an exported conversion.

[Raw samples](uint8-matmul/black.csv) and [per-shape results](uint8-matmul/summary.csv)
include times in ns and µs respectively, and memory and transfer counts
in bytes. Run from the repository root on Linux with CUDA.

```sh
cargo run --release --locked -p tensor-engine-cuda --example u8_product > run.csv
python3 benchmarks/performance/uint8-matmul/summarize.py run.csv
```

## Precision across sum tiles

#169 compares `execute_host_stream` with develop at `fe32290` (#168).
The test uses one 32,771-element row. For Float32 and Float64 the three
nonzero terms are 16,777,216, 1 and −16,777,216. The reference is 1.
Int8 uses 100, 100 and −100. Int64 uses MAX, 7 and −MAX. The middle
term moves between index 1 and the two positions straddling the first
baseline split. For a single tile the last two positions precede the
final term. Inputs and output buffers live in the callbacks.

| Same-budget outcomes | #168 | #169 |
| --- | ---: | ---: |
| Exact result | 81 | 144 |
| Float32 returned 0 instead of 1 | 18 | 0 |
| Integer split unsupported | 45 | 0 |

The 144 cases cover three backends, four types, four budgets and three
positions. The Mac ran CPU and Metal. CUDA ran on black. Metal Float64
uses CPU fallback. The CPU run sets device budget to zero. Other runs set
host and device budgets to the same value. Each cell below shows **#168 →
#169** median elapsed time in µs for Float32, including reads, transfers,
merging and writes. The two executables ran separately. Small timing
differences may include host load.

| Budget | Tiles | CPU | CUDA | Metal |
| ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 33 | 40.04 → 38.83 | 455.82 → 446.52 | 3336.04 → 3262.50 |
| 16 KiB | 9 | 29.96 → 28.42 | 154.09 → 147.13 | 1012.83 → 935.42 |
| 64 KiB | 3 | 28.92 → 27.54 | 66.85 → 75.63 | 334.33 → 348.42 |
| 512 KiB | 1 | 24.67 → 24.71 | 31.79 → 31.99 | 113.79 → 111.46 |

At 64 KiB CUDA took 13.13% longer. Device readback increased from 4 to
16 bytes per Float32 partial. The timing does not isolate the contribution
of transfers. At equal budgets the host reservation stayed at the limit for
the three split cases. The new tile holds six fewer Float32 inputs. At
4 KiB, device peak fell from 4,060 to 4,048 bytes. The single-tile case
kept 131,104 host bytes and 131,088 device bytes. Peaks are conservative
host tensor reservations and logical live device bytes. They exclude
callbacks, driver pools and backend-private workspace.

A second #169 sweep added 24 bytes to the three split budgets. This
restored the original widths of 1,014, 4,086 and 16,374 elements. All
27 matched-boundary results were exact, compared with 9 on #168. At
fixed boundaries the extra cost was 24 host bytes and 12 device bytes
per scalar Float32 sum on GPU. At 4 KiB the previously unsupported Int64
case used 66 tiles and took 48.00 µs on CPU, 845.53 µs on CUDA and
6,427.88 µs on Metal. There is no baseline time for rejected calls.

Each process warms once and records the median of nine calls per case.
For the same-budget Mac runs, five rounds alternate executable order.
Take the median per position across processes and then across the three
positions. CUDA and the matched-boundary sweep use one process per version.
The [summary](tile-sum/summary.csv) includes peaks in bytes and timings
for all types. The [baseline](tile-sum/base.csv), [new](tile-sum/wide.csv)
and [matched](tile-sum/match.csv) samples report nanoseconds. Empty timing
fields denote unsupported cases.

Copy `tensor-engine/examples/tile_sum.rs` into the same path on #168.
Run the first command on Mac and the second on black for each revision.
Append `-- --matched` only on #169. The last command regenerates the table
from the saved samples.

```sh
cargo run --locked --release -p tensor-engine --example tile_sum
cargo run --locked --release -p tensor-engine --example tile_sum --features cuda
python3 benchmarks/performance/tile-sum/summarize.py
```

## Integer products across K panels

#170 compares `DeviceSession::execute` on black (RTX 4070 Ti SUPER,
16,376 MiB reported VRAM) with develop at `17bc9d7` (#169). Both runs
enabled K tiling. All full products exceeded their GPU budgets. #169
used its ordinary CPU fallback for matching integer types. That path
recorded zero device bytes, zero transfers and zero tracked host scratch.
The comparison measures end-to-end host calls including panel staging,
synchronization and returning the result. The direct CPU tiled API is
tested for correctness separately.

### Weight larger than physical VRAM

The Int64 product has M = 1, K = 32,769 and N = 65,536. The weight
occupies 17,180,393,472 bytes (16 GiB + 512 KiB). Linux supplies zero
pages for untouched rows. Seven weight rows contain values. Both methods
read the dense layout and the CUDA path transfers every byte. This
tests device capacity and arithmetic, with less physical host RAM than
a fully populated random matrix would require. The first three terms
sum to three times Int64::MAX squared. The final three cancel them.
The middle term supplies the column index minus 32,768. All 65,536
results matched in each run.

| GPU budget | #169 CPU | #170 CUDA | Speedup | Peak device | Peak host scratch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 MiB | 16.255 s | 1.808 s | 8.99× | 255.50 MiB | 1.50 MiB |
| 512 MiB | 15.139 s | 1.109 s | 13.65× | 511.51 MiB | 1.50 MiB |

Each CUDA call uploaded 17,180,655,624 bytes including the left operand
and downloaded 1,572,864 bytes of completed accumulators. Each budget
ran once per revision, in ascending order. Page faults and warm caches
can affect the two times. Peaks are logical device reservations and
tracked host scratch. They exclude caller tensors, process memory, driver
pools and stack variables.

### Smaller products

Each row below covers all eight types. Speedup is baseline elapsed time
divided by panel elapsed time, using medians of five calls after one
warm-up per case. All results matched an independent Int128 reference.
The host uploads and downloads are bytes per call.

| M × K × N | Budget | Faster on GPU | Speedup range | H2D | D2H | Device peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 257 × 67 | 8 KiB | 0/8 | 0.073–0.328× | 17,990–143,920 | 4,824 | 6,368–8,184 |
| 3 × 257 × 67 | 16 KiB | 0/8 | 0.186–0.727× | 17,990–143,920 | 4,824 | 16,024–16,376 |
| 8 × 1,025 × 129 | 32 KiB | 1/8 | 0.253–1.585× | 140,425–1,123,400 | 24,768 | 27,612–32,440 |
| 8 × 1,025 × 129 | 64 KiB | 8/8 | 1.621–5.991× | 140,425–1,123,400 | 24,768 | 65,320–65,460 |

The worst regression was Int64 at 8 KiB, 38.18 to 525.56 µs. K tiling
remains opt-in. [Runtime details](../../tensor-engine-runtime/docs/memory-management.md#integer-products-along-k)
describe accumulator storage and fallback. CPU, CUDA and Metal tests
compare unsplit and split products for all types, including uneven tails,
overflow, cancellation in both directions, and saturation at the output.

[Summary](integer-panels/summary.csv), [baseline](integer-panels/base.csv),
[panels](integer-panels/panel.csv), [large baseline](integer-panels/base-large.csv)
and [large panels](integer-panels/panel-large.csv) include transfer counters
and memory peaks. Copy `tensor-engine-cuda/examples/integer_panels.rs`
into the same path on #169 and append `--baseline` to both executable
calls there. Run the summary command on #170.

```sh
cargo build --release --locked -p tensor-engine-cuda --example integer_panels
target/release/examples/integer_panels
target/release/examples/integer_panels --large
python3 benchmarks/performance/integer-panels/summarize.py
```

## Graph tiles on arbitrary axes

#171 compares one logical Float32 row on black (RTX 4070 Ti SUPER,
16,376 MiB). Transpose an N × 1 vector or an N × M matrix, broadcast
add a [1, M, 1] bias and fork into minimum and maximum over N. The
matrix layout requires strided reads when splitting M. Every trial
checked both outputs exactly against the input pattern. Separate
CPU, Metal and CUDA tests compare a rank-three fork and an interior
sum against unsplit execution, with two logical rows and uneven tails.

Times are median wall milliseconds after one warm-up, five samples for
small cases and two for oversized cases. Arrows go from #170 to #171.
Traffic combines both PCIe directions in bytes. Peaks are runtime-tracked
live tensor bytes, excluding caller buffers and driver allocations.

| Input | M × N | Budget MiB | ms | H2D + D2H | GPU peak | Host scratch peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vector | 513 × 257 | 1 | 0.035 → 0.037 | 7,184 | 531,468 | 0 |
| Vector | 2049 × 1025 | 4 | 0.971 → 0.144 | 8,200 → 36,888 | 8,200 → 4,194,284 | 8,405,008 → 16,368 |
| Vector | 2049 × 1025 | 16 | 0.060 → 0.060 | 28,688 | 8,417,292 | 0 |
| Matrix | 513 × 257 | 1 | 0.115 → 0.150 | 531,468 → 533,520 | 531,468 → 1,048,540 | 1,054,736 → 529,376 |
| Matrix | 2049 × 1025 | 4 | 4.964 → 1.182 | 0 → 8,425,488 | 0 → 4,192,244 | 16,801,808 → 2,101,248 |
| Matrix | 2049 × 1025 | 32 | 0.628 → 0.621 | 8,425,488 | 16,809,996 | 0 |
| Vector | 65536 × 65537 | 128 | 316.714 → 386.713 | 34,603,524 | 133,697,516 → 133,959,668 | 0 → 268,272 |
| Vector | 65536 × 65537 | 512 | 363.427 → 379.267 | 9,437,316 | 536,362,988 → 536,625,140 | 0 → 286,704 |

The largest broadcast result alone occupies 16 GiB + 256 KiB.
For safety #170 used caller-side panels of the same graph on these
two rows. A full CPU fallback could exhaust host RAM. Both revisions
ran 129 and 33 tiles respectively and transferred the same bytes.
Automatic partitioning was 22.10% and 4.36% slower. The additional
manual leading-axis rewrite in base.csv removes the transpose and is
excluded from the main comparison. At 4 MiB automatic partitioning
avoided a CPU fallback and reduced time by 85.20% and 76.19%.
At 1 MiB the matrix case became 30.94% slower with two tiles. The
planner checks capacity and does not predict the cost of strided copies.

[Summary and directional counters](axis-tiles/summary.csv).
Copy [the benchmark](../../tensor-engine-cuda/examples/axis_tiles.rs)
to #170 and run the first three commands there. Save the files together
with the two #171 runs in benchmarks/performance/axis-tiles.

```sh
cargo run --release -p tensor-engine-cuda --example axis_tiles -- --baseline > base.csv
cargo run --release -p tensor-engine-cuda --example axis_tiles -- --baseline --strided > base-strided.csv
cargo run --release -p tensor-engine-cuda --example axis_tiles -- --panels > panels.csv
cargo run --release -p tensor-engine-cuda --example axis_tiles > axis.csv
cargo run --release -p tensor-engine-cuda --example axis_tiles -- --strided > axis-strided.csv
python3 benchmarks/performance/axis-tiles/summarize.py
```

## Shared weights from storage

#172 on black used an RTX 4070 Ti SUPER and 32,092,368 KiB of physical
RAM (30.61 GiB). The Float32 weight file contains 32 GiB of nonzero
values written and synced to disk. Two opposite input rows multiply
K × 65536 weights. Every output was checked exactly. #171 read the same
file through a read-only mapping with synchronous K tiling. #172 used
positional reads into a bounded staging buffer. The host tensor budget
was the GPU budget plus 8 MiB. All sizes below are MiB except K and time.

| K | GPU budget | #171 ms | #172 ms | Process peak RSS #171 → #172 | Host scratch #171 → #172 | GPU peak both | H2D both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1025 | 32 | 179.03 | 197.81 | 656.3 → 431.2 | 0.50 → 32.26 | 31.75 | 256.26 |
| 4097 | 128 | 617.09 | 682.46 | 1423.0 → 527.4 | 0.50 → 128.29 | 127.75 | 1024.28 |
| 131072 | 128 | 31979.12 | 22265.59 | 10482.3 → 528.1 | 0.50 → 129.25 | 127.75 | 32769 |

D2H was 0.5 MiB throughout. Both methods consumed all 32 GiB in the
largest run. Explicit staging adds tracked scratch but keeps mapped
weight pages out of process RSS. Linux VmHWM includes CUDA setup and
resident mapped pages. It excludes unmapped filesystem cache. GPU peak
is the runtime's logical panel bound. [Raw data](storage-panels/results.csv)
includes Linux process disk reads and the reserved host bound.

Each mode ran once in a fresh process per size, mapped first, with a
file-specific DONTNEED hint before the timer. Time includes execution
and mapping or positional reads, excluding CUDA startup and validation.
The largest call took 30.4% less time, while the smaller calls took
10.5–10.6% more. System swap usage rose during the mapped run. Cache
and memory pressure make these single observations unsuitable for
predicting a general speedup.

The retry row times a fresh call in the same session after cancellation
on the second weight read. No output or live tracked tensor bytes remained.
Tests also inject a short read, verify a fresh read at offset zero and
check results after retry, including noncontiguous panels.

Copy [the example](../../tensor-engine-cuda/examples/storage_panels.rs)
to #171 for the mapped binary. Use a private immutable file and sufficient
disk and RAM headroom for the mapped baseline. From the repository root:

```sh
python3 benchmarks/performance/storage-panels/prepare.py weight.bin
cargo build --release -p tensor-engine-cuda --example storage_panels
# Save the #171 executable as ./mapped, then build on #172.
bin=target/release/examples/storage_panels
"$bin" retry 1025 32 weight.bin
for pair in "1025 32" "4097 128" "131072 128"; do
    set -- $pair
    ./mapped mapped "$@" weight.bin
    "$bin" stream "$@" weight.bin
done
```

## Resident weights in joint search

#173 reuses the [#165 compute and transfer prices](history/joint/prices.csv)
on black (RTX 4070 Ti SUPER). The test covers fork, join and multiple
exports, 8, 64 and 512 rows, and 64 × 64, 128 × 512 and 512 × 128
matrices. The two budgets are enough for one projection
(`4 × (rows × K + K × N + N + rows × N)` bytes) and 128 MiB.
The bounded search proved and matched the exhaustive minimum for all
162 combinations of graph, shape, budget and initial cache state.
Resident weights changed CPU/GPU or fusion counts in 13 of 54 cases,
including 12 changes in fusion count. The maximum absolute error against
CPU across both experiments was 7.46e-9 or less.

### Controlled initial state

The baseline uses #165's saved per-region fusion flags with keyed
execution. Both policies start empty, with the same resident set, or
after eviction. To start resident, prime shared slots in input order
while they fit, skipping any that exceed remaining space. A one-byte
budget on an intervening call forces a full cache drop for the evicted
state. Priming and eviction are outside the timer. For each case, discard
one warm-up and take nine samples, alternating order. Planning and host
execution are timed separately. The oracle runs once per state.

Arrows show region decisions → keyed joint search. Times and logical
GPU peaks are medians of 54 per-case medians. Traffic sums one median
H2D and D2H count per case. Changes are medians of paired percentages.
The last column includes preparing a fresh plan on each call.

| State | Plan µs | Execute µs | Traffic MiB | GPU peak KiB | Execution change | With planning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 2.18 → 30.76 | 116.10 → 108.85 | 49.38 → 37.99 | 416.75 → 272.25 | −19.14% | −6.90% |
| Resident | 2.08 → 33.76 | 85.67 → 80.05 | 36.99 → 29.88 | 418 → 418 | −12.77% | +18.55% |
| Evicted | 1.97 → 32.84 | 116.83 → 108.22 | 49.38 → 37.99 | 416.75 → 272.25 | −17.72% | −2.65% |

The largest execution regression was +61.32% for the resident 64-row
128 × 512 fork at 128 MiB. Both paths uploaded 32 KiB and downloaded
256 KiB. The joint optimum used five CPU operations, two GPU operations
and no fusion. It reduced peak storage from 922,112 to 692,736 bytes.
The additive estimate was 75.38 µs. Agreement with exhaustive search
only validates the minimum of that estimate. The older unkeyed joint
planner is also recorded for cold starts (paired change −0.46%).

### Reusing a prepared plan

Start empty and let each policy populate its own cache for 12 calls.
Compare calls 4–12, including any automatic replanning inside execution.
The unkeyed joint planner cannot retain weights. It ran in 107.54 µs
versus 84.14 µs for keyed search, with a paired median change of −1.27%
and 40 wins in 54 cases. Aggregate transfers fell from 37.99 to
29.52 MiB. Both median GPU peaks were 272.25 KiB. In the 26 cases with
nonzero median matched bytes, the paired median change was −15.73%.
Against region decisions the paired median was −14.33% with 38 wins.
These are blocked runs with a different cache history from the controlled
comparison.

[Controlled observations](history/resident-joint/black.csv.gz) and
[reuse observations](history/resident-joint/reuse.csv.gz) include
directional bytes, matched bytes, evictions, reloads and logical device
peaks. In the summary, each baseline row compares keyed execution with
that baseline. Run from the repository root on a CUDA host.

```sh
cargo build --release --locked -p tensor-engine-cuda --example joint
prices=benchmarks/performance/history/joint/prices.csv
out=benchmarks/performance/history/resident-joint
target/release/examples/joint --resident="$prices" | gzip -c > "$out/black.csv.gz"
target/release/examples/joint --resident="$prices" --reuse | gzip -c > "$out/reuse.csv.gz"
python3 -B benchmarks/performance/resident_joint.py
```

## Direct column reductions

On black (RTX 4070 Ti SUPER), #174 compares decoding first with computing
min, max, valid count and nonzero count together from compressed ALP and T64
blocks. [Column semantics](../../tensor-engine-core/docs/tensor-semantics.md#reduce-a-compressed-block)
define the treatment of NaNs and incomplete values. All four fields matched
the CPU reference exactly for every benchmark case. The codec tests also
check all 334 ClickHouse fixtures, truncated input and partial tails.

| Backend | Blocks | Median time change across 8 cases | Faster cases |
| --- | ---: | ---: | ---: |
| CPU | 1 | −0.83% | 7 |
| CPU | 1,024 | −1.45% | 6 |
| CUDA | 1 | −4.65% | 8 |
| CUDA | 1,024 | −2.72% | 7 |

CUDA results for 1,024 copies of each block follow. Pairs show explicit
decode first and direct reduction second. Both paths return 36,864 bytes
per batch (32 bytes of summary and 4 bytes of status per block).

| Fixture | Time (µs) | Change | Upload (bytes) | Peak device buffers (bytes) |
| --- | ---: | ---: | ---: | ---: |
| ALP RD Float32 exceptions | 407.30 / 409.81 | +0.62% | 5,102,592 | 11,512,832 / 5,368,832 |
| ALP RD Float64 | 988.02 / 978.84 | −0.93% | 14,130,176 | 31,943,680 / 14,740,480 |
| ALP Float32 exceptions | 304.99 / 294.80 | −3.34% | 3,189,760 | 9,600,000 / 3,456,000 |
| ALP Float64 decimal | 313.80 / 307.18 | −2.11% | 3,137,536 | 20,951,040 / 3,747,840 |
| T64 bit Int32 | 55.71 / 47.27 | −15.14% | 206,848 | 1,189,888 / 358,400 |
| T64 bit mask UInt64 | 121.24 / 113.05 | −6.75% | 518,144 | 14,129,152 / 1,013,760 |
| T64 byte Int64 | 116.38 / 103.86 | −10.76% | 501,760 | 14,112,768 / 997,376 |
| T64 byte mask UInt8 | 343.53 / 338.14 | −1.57% | 2,373,632 | 11,971,584 / 2,754,560 |

Both CUDA paths upload compressed bytes padded to eight bytes per batch
and 48 bytes of metadata per block. Host traffic is identical. Direct
reduction removes the decoded column allocation and its global write and
reread. Peak is the sum of live application device buffers, including
scratch and outputs. It excludes driver overhead and on-chip memory.
Transfer counts are payload sizes. Physical DRAM traffic was not measured.

CPU uses no device transfers. Its peak column staging payload falls from
6,000 to 4,096 bytes for Float32, 16,800 to 8,192 for Float64 and
812–12,808 to 512 for T64. Both CPU paths reuse storage across blocks.
This excludes parser state, dictionaries and process overhead. CPU batch
changes ranged from −2.19% to +1.12%. Small differences may reflect noise.

Each case uses the median of 18 wall times, reversing order in round two
and discarding one warmup per mode per round. CUDA includes upload, parsing,
optional decode, reduction, download and synchronization with preallocated
buffers. Results are checked after each round. CPU checks every block inside
the timed loop. Repeating one fixture tests batching with a hot host input.

Reproduce on Linux with CUDA or inspect [saved trials](history/codec-reduce/black.csv.gz)
with the second command.

```sh
cargo run --locked --release -p tensor-engine-cuda --example codec_reduce > reduce.csv
python3 benchmarks/performance/codec_reduce.py
```
