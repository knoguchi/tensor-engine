# CUDA memory budget and transfer costs

For a batch of 1,024 rows, increasing the graph budget from 12 to 16 MiB
eliminated one round trip of a 4 MiB intermediate. Median latency fell
from 5.091 to 3.687 ms (28%). Both runs executed all five operations on
the GPU. For a single row, CPU execution was faster than every CUDA case.

## Reproduce the measurement

Use Linux with an NVIDIA GPU, the CUDA driver and nvcc. Run from the
workspace root. The [benchmark](../../tensor-engine-cuda/examples/budget/sweep.rs)
writes one CSV row per measured call. The [summary script](summary.py)
uses only the Python standard library.

```bash
mkdir -p target
cargo run --release --locked -p tensor-engine-cuda --example budget > target/budget.csv
python3 benchmarks/cuda-budget/summary.py < target/budget.csv
```

To inspect the recorded run, use [samples.csv](samples.csv) as the script's input.

## Workload and placement

Each input row has 1,024 Float32 values. Two independent products use
different shared 1,024 × 1,024 matrices. Evaluate the following steps in
order, with elementwise squares and addition.

```text
A = X @ W
B = Y @ V
C = B * B
D = A * A
output = C + D
```

Let T be the size of one batch of activations (4 KiB per row) and W the
size of one weight matrix (4 MiB). The [runtime budget](../../tensor-engine-runtime/docs/memory-management.md#placement-on-one-device)
covers live device buffers within one call. The CUDA kernels here request
zero workspace. The budget does not limit total driver or allocator memory.

- **Zero** runs the single-threaded CPU baseline.
- **2T** fits each square. The CPU computes both products and the final sum.
- **3T** fits the sum as well. At 1,024 rows this equals W + 2T.
- **W + 2T** fits a product. To compute B the runtime downloads A, then
  uploads A again for D. Total traffic is 2W + 5T.
- **W + 3T** keeps A resident. The two input batches and both matrices
  travel to the GPU, and only the result returns. Total traffic is 2W + 3T.
- **64 MiB** checks whether extra headroom changes placement.

## Results

The [recorded run](samples.csv) used an Intel Core i7-14700KF and a GeForce
RTX 4070 Ti SUPER on Linux x86-64, driver 595.112.07, nvcc 13.1.115 and
rustc 1.100.0-nightly (e7769602a). The engine was at `e07b509`.
Each row below summarizes 31 calls after five warmups per condition.
The benchmark rotates budget order each round and skips duplicate budgets.

H→D and D→H count the payload bytes passed to `Device::upload` and
`Device::download` per call, excluding protocol overhead. The timer surrounds
synchronous `execute_on`, including planning, allocations, copies, CPU work,
kernels and synchronization. Device creation, graph resolution, input generation
and output validation are outside the timer. The p95 uses nearest rank.
A CPU / median ratio above one means a speedup over the zero budget.

| Rows | Budget KiB | GPU ops | H→D KiB | D→H KiB | Median ms | p95 ms | CPU / median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 | 0.093 | 0.132 | 1.00× |
| 1 | 8 | 2 | 8 | 8 | 0.130 | 0.168 | 0.71× |
| 1 | 12 | 3 | 8 | 4 | 0.130 | 0.166 | 0.71× |
| 1 | 4104 | 5 | 8204 | 8 | 0.642 | 0.658 | 0.14× |
| 1 | 4108 | 5 | 8200 | 4 | 0.630 | 0.651 | 0.15× |
| 1 | 65536 | 5 | 8200 | 4 | 0.629 | 0.637 | 0.15× |
| 64 | 0 | 0 | 0 | 0 | 2.073 | 2.319 | 1.00× |
| 64 | 512 | 2 | 512 | 512 | 2.189 | 2.414 | 0.95× |
| 64 | 768 | 3 | 512 | 256 | 2.152 | 2.411 | 0.96× |
| 64 | 4608 | 5 | 8960 | 512 | 0.875 | 0.928 | 2.37× |
| 64 | 4864 | 5 | 8704 | 256 | 0.804 | 0.851 | 2.58× |
| 64 | 65536 | 5 | 8704 | 256 | 0.806 | 0.853 | 2.57× |
| 1024 | 0 | 0 | 0 | 0 | 28.688 | 29.414 | 1.00× |
| 1024 | 8192 | 2 | 8192 | 8192 | 29.769 | 30.553 | 0.96× |
| 1024 | 12288 | 5 | 20480 | 8192 | 5.091 | 5.267 | 5.63× |
| 1024 | 16384 | 5 | 16384 | 4096 | 3.687 | 4.341 | 7.78× |
| 1024 | 65536 | 5 | 16384 | 4096 | 3.624 | 3.769 | 7.92× |

All 527 measured outputs matched the CPU reference with zero maximum
absolute error for these deterministic inputs. The benchmark checks every
element against `1e-5 * max(1, abs(reference))`.

## Interpretation

At 64 rows the extra 256 KiB of budget from 4,608 to 4,864 KiB removes
512 KiB of transfers. At 1,024 rows the same change in placement saves
8 MiB. Increasing the budget beyond that point leaves traffic unchanged.

Without a session, each CUDA product uploads its weight matrix on every
call. Even a single row incurs 8 MiB of weight uploads across the two
products. These results exclude the separate CUDA matrix cache and LLM
inference.

## Weight residency

Use a [DeviceSession](../../tensor-engine-runtime/docs/memory-management.md#keep-weights-across-calls)
and a different stable key for each matrix. The benchmark creates an empty
cache for the cold call and repeats the same workload immediately with the
same keys. The control uses no keys. Each round alternates whether the
control runs before or after the pair. Cache clearing between pairs and
output validation are outside the timer.

```bash
python3 benchmarks/performance/run.py residency target/residency.json.gz
python3 benchmarks/performance/compare.py \
    benchmarks/performance/history/0.3.0-dev-residency.json.gz target/residency.json.gz
```

On the same RTX 4070 Ti SUPER, we reran the [previous implementation](pre-residency.csv.gz)
at `7c8d0a9` immediately before the [session implementation](../performance/history/0.3.0-dev-residency.json.gz)
at `8596f4c`. The new sweep adds a budget of 2W + 3T for each batch size.
Those budgets have an unkeyed control in the new build only. All 527 previous
and 1,860 new measured calls matched the CPU output exactly for these inputs.

The table shows median milliseconds over 31 samples after five warmups.
Upload columns compare the control and warm calls. Downloads were identical
across phases. All sizes are KiB per call except the budget, also in KiB.

| Rows | Budget | Previous | Control | Cold | Warm | Upload control | Upload warm | Download |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4104 | 0.6417 | 0.6344 | 0.6351 | 0.6338 | 8204 | 8204 | 8 |
| 1 | 4108 | 0.6312 | 0.6234 | 0.6228 | 0.6245 | 8200 | 8200 | 4 |
| 1 | 8204 | - | 0.6234 | 0.6227 | 0.0812 | 8200 | 8 | 4 |
| 1 | 65536 | 0.6316 | 0.6238 | 0.6239 | 0.0813 | 8200 | 8 | 4 |
| 64 | 4608 | 0.8787 | 0.874 | 0.8738 | 0.873 | 8960 | 8960 | 512 |
| 64 | 4864 | 0.802 | 0.7945 | 0.7936 | 0.7965 | 8704 | 8704 | 256 |
| 64 | 8960 | - | 0.7916 | 0.7944 | 0.2525 | 8704 | 512 | 256 |
| 64 | 65536 | 0.8084 | 0.7893 | 0.7945 | 0.2516 | 8704 | 512 | 256 |
| 1024 | 12288 | 5.136 | 4.7381 | 5.0982 | 4.4658 | 20480 | 20480 | 8192 |
| 1024 | 16384 | 3.7132 | 3.6349 | 3.6391 | 3.3296 | 16384 | 12288 | 4096 |
| 1024 | 20480 | - | 3.6444 | 3.6245 | 3.0268 | 16384 | 8192 | 4096 |
| 1024 | 65536 | 3.655 | 3.6444 | 3.6403 | 3.023 | 16384 | 8192 | 4096 |

At 64 MiB all three batches save exactly 8 MiB of uploads per warm call.
The one-row case falls from 0.6316 to 0.0813 ms. Larger batches spend
more time computing and transferring activations, so the relative gain
decreases.

At 1,024 rows, 12 MiB leaves no cached matrix. The timing difference
there cannot be attributed to reuse. At 16 MiB the second matrix survives
the first product of the next call, saving 4 MiB. At 20 MiB both matrices
survive. At 64 rows and a 4,864 KiB budget one matrix remains at the end
but must be evicted before the first product of the next call. Check actual
upload bytes as well as retained bytes when sizing a session.

## Competing models

Four models take turns on one GPU. Each has a distinct 4 MiB Float32
weight matrix of shape 1024 × 1024. One request multiplies a batch by one
matrix and returns the result to the host. The [driver](../../tensor-engine-cuda/examples/budget/models.rs)
runs three sequences of 12 model IDs, starting each with an empty cache.

| Sequence | Model IDs | Access pattern |
| --- | --- | --- |
| cycle | 012301230123 | Round robin |
| hot | 001200230031 | Repeated demand for model 0 |
| shift | 001212332121 | Demand moves away from model 0 |

The [recording](models.csv.gz) on black at commit `21d90c4` used an
RTX 4070 Ti SUPER, driver 595.112.07 and Core i7-14700KF. With space for
two weights plus input and output, only hot and shift changed the number
of transfers. Median elapsed time covers all 12 requests in milliseconds.

| Rows | Peak MiB | Cycle LRU / second chance | Hot LRU / second chance | Shift LRU / second chance |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.008 | 3.580 / 3.579 | 2.184 / 1.918 | 1.635 / 1.909 |
| 64 | 8.5 | 4.471 / 4.434 | 3.015 / 2.739 | 2.452 / 2.722 |
| 256 | 10 | 6.794 / 6.801 | 5.331 / 5.043 | 4.801 / 5.073 |

At 64 rows, second chance protected a previously reused model for one
eviction pass. On hot this raised hits from 5 to 6, cut uploads from 31
to 27 MiB and saved 9.2%. On shift the stale protection cost one hit
(7 to 6), increased uploads from 23 to 27 MiB and added 11.0%. Both
downloaded 3 MiB. Cycle had zero hits until all four weights fit.
With one, three or four slots the policies had identical transfer counts
on every sequence. Keep LRU as the default for changing workloads.

Each nonzero budget adds two batch buffers to the specified weight slots.
Zero runs on CPU only. Peak bytes include idle weights and the active
session's logical peak. Cached bytes are measured after the sequence.
Elapsed time includes planning, eviction, allocation, execution, transfers
and synchronization. Blocked time sums the host time in upload, download
and finish, which can include queued computation. It overlaps elapsed time.
Resolution and comparison against CPU results are outside the timer.
The driver checks every result within 1e-5 times the larger of one and
the absolute reference. One warm-up sweep precedes 11 measured sweeps
with rotating capacity order and alternating policy order. The 891 samples
cover serialized requests with equal weight sizes.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
taskset -c 2 target/release/examples/budget --models > target/models.csv
python3 benchmarks/cuda-budget/models.py target/models.csv
python3 benchmarks/cuda-budget/models.py benchmarks/cuda-budget/models.csv.gz
```

## Weight eviction

On black, keeping part of the oldest model cut upload volume and median
elapsed time in 16 of 24 paired cases. The largest saving came when three
models totaling 17 MiB took turns with 16 MiB of weight capacity. Whole
model LRU missed on every call. WeightCost reused 42 MiB across the 12
requests and saved 55.1% of elapsed time. Its logical peak increased by
2 MiB. In the eight cases with equal upload volume, time saved ranged
from −1.9% to +0.8%. The peak increased by up to 4 MiB across the sweep,
always within budget. These results compare two eviction strategies and
do not isolate the effect of calibration alone.

The [benchmark](../../tensor-engine-cuda/examples/budget/models/weights.rs)
runs three serial Float32 matrix products on 32 rows. The matrices have
shapes W×W, W×H and H×W. Models 0, 1 and 2 use H of 512, 1024 and 2048.
Their weights occupy 3, 5 and 9 MiB at W=512 or 8, 12 and 20 MiB at W=1024.
Cycle requests 012012012012 and hot requests 220212202122. The budget adds
0.3125 or 0.375 MiB respectively by width for the largest activation pair.
Downloads total 0.75 or 1.5 MiB respectively for every sequence.
Peak includes idle weights plus the active session's logical high water
mark. CUDA context and allocator overhead are excluded.

Both policies visit models in LRU order. WeightCost can stop partway
through a model, dropping weights with the lowest upload cost per useful
byte first. Upload costs use the [#81 calibration](../performance/placement.py)
for 1, 2, 4 and 8 MiB. Operation placement is identical. The CPU reference
checks every output outside the timer. The timer sums synchronous calls
including eviction, uploads, computation, export and cache updates.
Each sequence starts cold. After one warm-up sweep, 11 sweeps rotate
capacity order and alternate policy order. The [528 samples](weights.csv.gz)
were recorded at `8248022` on an RTX 4070 Ti SUPER with driver 595.112.07.

Each pair below reports whole-model LRU first and WeightCost second.
Times are medians per 12 requests.

| Width | Sequence | Weight MiB | Time ms | Time saved | H2D MiB | Peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | cycle | 9 | 8.733 / 8.664 | 0.8% | 68.75 / 68.75 | 9.3125 / 9.3125 |
| 512 | cycle | 10 | 8.637 / 8.691 | -0.6% | 68.75 / 68.75 | 9.3125 / 10.3125 |
| 512 | cycle | 12 | 8.553 / 8.154 | 4.7% | 68.75 / 65.75 | 12.125 / 12.3125 |
| 512 | cycle | 14 | 8.524 / 6.965 | 18.3% | 68.75 / 53.75 | 14.3125 / 14.3125 |
| 512 | cycle | 16 | 8.515 / 3.822 | 55.1% | 68.75 / 26.75 | 14.3125 / 16.3125 |
| 512 | cycle | 17 | 2.740 / 2.792 | -1.9% | 17.75 / 17.75 | 17.3125 / 17.3125 |
| 512 | hot | 9 | 7.347 / 6.307 | 14.2% | 61.75 / 51.75 | 9.3125 / 9.3125 |
| 512 | hot | 10 | 7.371 / 5.453 | 26.0% | 61.75 / 43.75 | 9.3125 / 10.3125 |
| 512 | hot | 12 | 5.732 / 4.820 | 15.9% | 43.75 / 35.75 | 12.3125 / 12.3125 |
| 512 | hot | 14 | 3.711 / 3.650 | 1.6% | 25.75 / 24.75 | 14.3125 / 14.3125 |
| 512 | hot | 16 | 3.769 / 3.060 | 18.8% | 25.75 / 19.75 | 14.3125 / 16.3125 |
| 512 | hot | 17 | 2.915 / 2.909 | 0.2% | 17.75 / 17.75 | 17.3125 / 17.3125 |
| 1024 | cycle | 20 | 18.141 / 18.225 | -0.5% | 161.5 / 161.5 | 20.375 / 20.375 |
| 1024 | cycle | 24 | 17.704 / 17.611 | 0.5% | 161.5 / 161.5 | 20.375 / 24.375 |
| 1024 | cycle | 28 | 18.128 / 15.542 | 14.3% | 161.5 / 137.5 | 28.1875 / 28.375 |
| 1024 | cycle | 32 | 19.847 / 14.464 | 27.1% | 161.5 / 125.5 | 32.375 / 32.375 |
| 1024 | cycle | 36 | 20.305 / 9.828 | 51.6% | 161.5 / 77.5 | 32.375 / 36.375 |
| 1024 | cycle | 40 | 5.847 / 5.879 | -0.5% | 41.5 / 41.5 | 40.375 / 40.375 |
| 1024 | hot | 20 | 15.673 / 12.396 | 20.9% | 141.5 / 109.5 | 20.375 / 20.375 |
| 1024 | hot | 24 | 15.403 / 11.105 | 27.9% | 141.5 / 93.5 | 20.375 / 24.375 |
| 1024 | hot | 28 | 11.757 / 8.962 | 23.8% | 101.5 / 69.5 | 28.375 / 28.375 |
| 1024 | hot | 32 | 8.635 / 7.626 | 11.7% | 61.5 / 57.5 | 32.375 / 32.375 |
| 1024 | hot | 36 | 8.750 / 6.804 | 22.2% | 61.5 / 49.5 | 32.375 / 36.375 |
| 1024 | hot | 40 | 5.968 / 5.935 | 0.6% | 41.5 / 41.5 | 40.375 / 40.375 |

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
taskset -c 2 target/release/examples/budget --weights > target/weights.csv
python3 benchmarks/cuda-budget/weights.py target/weights.csv
python3 benchmarks/cuda-budget/weights.py benchmarks/cuda-budget/weights.csv.gz
```
