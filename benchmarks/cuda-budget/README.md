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

## Weight pricing

Keeping part of an idle model accounts for most of the savings in the
[weight eviction sweep](#weight-eviction). With one sequence per case,
whole-model LRU uploaded 1,996 MiB in 894 calls. Weight eviction priced
by bytes uploaded 1,613 MiB in 797 calls (19.2% fewer bytes). Substituting
measured prices increased that to 1,621 MiB in 804 calls. Both weight
policies reached identical logical peaks in all 24 cases. Neither changes
the result downloads. Use the byte fallback as a starting point for this
workload. No runtime default changed.

Only the [byte samples](weight-bytes.csv.gz) were collected for #92
on black at `9a2e577` with the same GPU, driver, inputs, CPU affinity,
capacity rotation and trial count. The [other two series](weights.csv.gz)
come from #91. The new run uses WeightCost without a cost table. The
[report](weights.py) replays cache decisions, checks total upload counts
and bytes against each of the 792 samples, and estimates weight upload
time by summing #81 medians. Estimates exclude input batches and compute.

Measured pricing changed upload counts or bytes in four cases, all at
width 1024. For an 8 MiB shortfall, the byte rule breaks a tie in favor
of one 8 MiB weight. The calibrated rule prefers two 4 MiB weights
(537,564 ns combined versus 549,084 ns). What gets requested later matters.
For cycle at 28 MiB calibration saved 12 MiB, but at 32 MiB it added
12 MiB. On hot it added two uploads at 20 MiB without changing bytes,
and added 8 MiB at 24 MiB. The local price cannot predict future reuse.

Wall times come from separate runs. Even in the 20 cases with equal
transfer counts and bytes, the measured pricing time savings ranged from
−3.8% to +14.9%. At full residency (width 1024, 40 MiB) neither policy
evicts anything, yet the difference exceeded 11%. The timing columns
describe observed differences and cannot establish a calibration speedup.

Triples show LRU / byte pricing / measured pricing. Capacity excludes
activations. Granularity is the time saved from LRU to bytes, pricing
from bytes to measured costs. Each time is the median for 12 requests.

| Width | Trace | MiB | Time ms | Granularity | Pricing | H2D MiB | Uploads | Peak MiB | Est. weight ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | cycle | 9 | 8.733 / 8.470 / 8.664 | +3.0% | -2.3% | 68.75 / 68.75 / 68.75 | 48 / 48 / 48 | 9.3125 / 9.3125 / 9.3125 | 5.025 / 5.025 / 5.025 |
| 512 | cycle | 10 | 8.637 / 8.382 / 8.691 | +3.0% | -3.7% | 68.75 / 68.75 / 68.75 | 48 / 48 / 48 | 9.3125 / 10.3125 / 10.3125 | 5.025 / 5.025 / 5.025 |
| 512 | cycle | 12 | 8.553 / 8.061 / 8.154 | +5.8% | -1.2% | 68.75 / 65.75 / 65.75 | 48 / 45 / 45 | 12.125 / 12.3125 / 12.3125 | 5.025 / 4.771 / 4.771 |
| 512 | cycle | 14 | 8.524 / 6.710 / 6.965 | +21.3% | -3.8% | 68.75 / 53.75 / 53.75 | 48 / 42 / 42 | 14.3125 / 14.3125 / 14.3125 | 5.025 / 3.964 / 3.964 |
| 512 | cycle | 16 | 8.515 / 3.879 / 3.822 | +54.4% | +1.5% | 68.75 / 26.75 / 26.75 | 48 / 30 / 30 | 14.3125 / 16.3125 / 16.3125 | 5.025 / 2.020 / 2.020 |
| 512 | cycle | 17 | 2.740 / 2.742 / 2.792 | -0.1% | -1.8% | 17.75 / 17.75 / 17.75 | 21 / 21 / 21 | 17.3125 / 17.3125 / 17.3125 | 1.256 / 1.256 / 1.256 |
| 512 | hot | 9 | 7.347 / 6.252 / 6.307 | +14.9% | -0.9% | 61.75 / 51.75 / 51.75 | 39 / 35 / 35 | 9.3125 / 9.3125 / 9.3125 | 4.380 / 3.673 / 3.673 |
| 512 | hot | 10 | 7.371 / 5.406 / 5.453 | +26.7% | -0.9% | 61.75 / 43.75 / 43.75 | 39 / 33 / 33 | 9.3125 / 10.3125 / 10.3125 | 4.380 / 3.135 / 3.135 |
| 512 | hot | 12 | 5.732 / 4.829 / 4.820 | +15.7% | +0.2% | 43.75 / 35.75 / 35.75 | 33 / 31 / 31 | 12.3125 / 12.3125 / 12.3125 | 3.135 / 2.597 / 2.597 |
| 512 | hot | 14 | 3.711 / 3.635 / 3.650 | +2.0% | -0.4% | 25.75 / 24.75 / 24.75 | 27 / 26 / 26 | 14.3125 / 14.3125 / 14.3125 | 1.890 / 1.805 / 1.805 |
| 512 | hot | 16 | 3.769 / 3.061 / 3.060 | +18.8% | +0.0% | 25.75 / 19.75 / 19.75 | 27 / 23 / 23 | 14.3125 / 16.3125 / 16.3125 | 1.890 / 1.426 / 1.426 |
| 512 | hot | 17 | 2.915 / 2.850 / 2.909 | +2.2% | -2.1% | 17.75 / 17.75 / 17.75 | 21 / 21 / 21 | 17.3125 / 17.3125 / 17.3125 | 1.256 / 1.256 / 1.256 |
| 1024 | cycle | 20 | 18.141 / 20.459 / 18.225 | -12.8% | +10.9% | 161.5 / 161.5 / 161.5 | 48 / 48 / 48 | 20.375 / 20.375 / 20.375 | 10.947 / 10.947 / 10.947 |
| 1024 | cycle | 24 | 17.704 / 18.832 / 17.611 | -6.4% | +6.5% | 161.5 / 161.5 / 161.5 | 48 / 48 / 48 | 20.375 / 24.375 / 24.375 | 10.947 / 10.947 / 10.947 |
| 1024 | cycle | 28 | 18.128 / 18.319 / 15.542 | -1.1% | +15.2% | 161.5 / 149.5 / 137.5 | 48 / 45 / 45 | 28.1875 / 28.375 / 28.375 | 10.947 / 10.140 / 9.299 |
| 1024 | cycle | 32 | 19.847 / 14.550 / 14.464 | +26.7% | +0.6% | 161.5 / 113.5 / 125.5 | 48 / 39 / 42 | 32.375 / 32.375 / 32.375 | 10.947 / 7.687 / 8.493 |
| 1024 | cycle | 36 | 20.305 / 10.437 / 9.828 | +48.6% | +5.8% | 161.5 / 77.5 / 77.5 | 48 / 30 / 30 | 32.375 / 36.375 / 36.375 | 10.947 / 5.156 / 5.156 |
| 1024 | cycle | 40 | 5.847 / 6.635 / 5.879 | -13.5% | +11.4% | 41.5 / 41.5 / 41.5 | 21 / 21 / 21 | 40.375 / 40.375 / 40.375 | 2.737 / 2.737 / 2.737 |
| 1024 | hot | 20 | 15.673 / 13.727 / 12.396 | +12.4% | +9.7% | 141.5 / 109.5 / 109.5 | 39 / 33 / 35 | 20.375 / 20.375 / 20.375 | 9.574 / 7.401 / 7.378 |
| 1024 | hot | 24 | 15.403 / 10.884 / 11.105 | +29.3% | -2.0% | 141.5 / 85.5 / 93.5 | 39 / 31 / 33 | 20.375 / 24.375 / 24.375 | 9.574 / 5.742 / 6.280 |
| 1024 | hot | 28 | 11.757 / 10.531 / 8.962 | +10.4% | +14.9% | 101.5 / 69.5 / 69.5 | 33 / 29 / 29 | 28.375 / 28.375 / 28.375 | 6.840 / 4.644 / 4.644 |
| 1024 | hot | 32 | 8.635 / 8.647 / 7.626 | -0.1% | +11.8% | 61.5 / 57.5 / 57.5 | 27 / 26 / 26 | 32.375 / 32.375 / 32.375 | 4.106 / 3.838 / 3.838 |
| 1024 | hot | 36 | 8.750 / 7.602 / 6.804 | +13.1% | +10.5% | 61.5 / 49.5 / 49.5 | 27 / 23 / 23 | 32.375 / 36.375 / 36.375 | 4.106 / 3.274 / 3.274 |
| 1024 | hot | 40 | 5.968 / 6.721 / 5.935 | -12.6% | +11.7% | 41.5 / 41.5 / 41.5 | 21 / 21 / 21 | 40.375 / 40.375 / 40.375 | 2.737 / 2.737 / 2.737 |

To reuse #91 and collect only the additional series, run the following.
For a fully offline comparison replace `target/weight-bytes.csv` in the
last command with `benchmarks/cuda-budget/weight-bytes.csv.gz`.

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
taskset -c 2 target/release/examples/budget --weight-bytes > target/weight-bytes.csv
python3 benchmarks/cuda-budget/weights.py benchmarks/cuda-budget/weights.csv.gz target/weight-bytes.csv
```

## Weight frequency

Recent use helped when a model was called in bursts. The frequency policy
counts calls retaining each weight over the last four successful requests.
It evicts the least frequent weights first, using model recency and byte
pricing to break ties. The window spans one burst and two intervening
requests. This is an opt-in policy. The runtime still defaults to LRU.

We reused all 264 [byte samples from #92](weight-bytes.csv.gz) for cycle
and hot. The [new recording](weight-frequency.csv.gz) contains 792 samples
from black at `10e57b1` on the RTX 4070 Ti SUPER. We measured frequency
on all four traces and added byte pricing only on the two new traces.
The [weight eviction protocol](#weight-eviction) uses 32 rows, 12 requests
per cold sequence, 11 measured trials and one warm-up. Each number below
sums one sequence per capacity and width. D2H remained 0.75 MiB at width
512 and 1.5 MiB at width 1024 per sequence.

| Trace | Requests | Byte H2D MiB | Frequency H2D MiB | Comparison |
| --- | --- | ---: | ---: | --- |
| cycle | 012012012012 | 1006.5 | 1006.5 | Saved baseline |
| hot | 220212202122 | 606.5 | 599.5 | Saved baseline |
| burst | 001200120012 | 789.5 | 725.5 | Alternating policies |
| shift | 001200112011 | 689.5 | 624.5 | Alternating policies |

On the original 24 cases, H2D fell by only 7 MiB (0.43%). Three cases
improved, 20 were unchanged and one regressed. At width 1024 and 24 MiB
on hot, the frequency policy uploaded 93.5 versus 85.5 MiB. Peak logical
bytes matched throughout. **Historical latency differences cannot be
attributed to eviction.** Even with all weights resident, elapsed time
fell by 23–30% between runs.

On the 24 new cases both policies ran in alternating order. The 16 cases
with fewer uploads by volume also ran faster. The largest observed saving
was 23.1% on burst at width 1024 and 28 MiB. With all weights resident,
frequency took up to 1.3% longer. Peak logical memory fell by 1 MiB on
burst at width 512 and 14 MiB, and otherwise matched. These short traces
cannot establish an optimal window or predict every popularity change.

The [report](weights.py) checks all 1,056 samples against a replay with
explicit per-slot timestamps. Each pair lists byte pricing then frequency.
Times are medians in ms for the full sequence. The weight budget excludes
the activation allowance. Peak includes activations and idle weights.

| Width | Sequence | Weight MiB | Time ms | Observed time change (positive is faster) | H2D MiB | Peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | cycle | 9 | 8.470 / 6.077 | 28.3% | 68.75 / 68.75 | 9.3125 / 9.3125 |
| 512 | cycle | 10 | 8.382 / 6.116 | 27.0% | 68.75 / 68.75 | 10.3125 / 10.3125 |
| 512 | cycle | 12 | 8.061 / 5.737 | 28.8% | 65.75 / 65.75 | 12.3125 / 12.3125 |
| 512 | cycle | 14 | 6.710 / 4.865 | 27.5% | 53.75 / 53.75 | 14.3125 / 14.3125 |
| 512 | cycle | 16 | 3.879 / 2.894 | 25.4% | 26.75 / 26.75 | 16.3125 / 16.3125 |
| 512 | cycle | 17 | 2.742 / 2.104 | 23.3% | 17.75 / 17.75 | 17.3125 / 17.3125 |
| 512 | hot | 9 | 6.252 / 4.268 | 31.7% | 51.75 / 45.75 | 9.3125 / 9.3125 |
| 512 | hot | 10 | 5.406 / 4.025 | 25.5% | 43.75 / 42.75 | 10.3125 / 10.3125 |
| 512 | hot | 12 | 4.829 / 3.588 | 25.7% | 35.75 / 35.75 | 12.3125 / 12.3125 |
| 512 | hot | 14 | 3.635 / 2.736 | 24.7% | 24.75 / 24.75 | 14.3125 / 14.3125 |
| 512 | hot | 16 | 3.061 / 2.382 | 22.2% | 19.75 / 19.75 | 16.3125 / 16.3125 |
| 512 | hot | 17 | 2.850 / 2.161 | 24.2% | 17.75 / 17.75 | 17.3125 / 17.3125 |
| 512 | burst | 9 | 4.745 / 4.693 | 1.1% | 51.75 / 51.75 | 9.3125 / 9.3125 |
| 512 | burst | 10 | 4.667 / 4.519 | 3.2% | 51.75 / 49.75 | 10.3125 / 10.3125 |
| 512 | burst | 12 | 4.493 / 3.956 | 12.0% | 49.75 / 43.75 | 12.3125 / 12.3125 |
| 512 | burst | 14 | 3.989 / 3.414 | 14.4% | 41.75 / 35.75 | 14.3125 / 13.3125 |
| 512 | burst | 16 | 2.637 / 2.468 | 6.4% | 23.75 / 21.75 | 16.3125 / 16.3125 |
| 512 | burst | 17 | 2.086 / 2.100 | -0.7% | 17.75 / 17.75 | 17.3125 / 17.3125 |
| 512 | shift | 9 | 4.206 / 4.059 | 3.5% | 42.75 / 42.75 | 9.3125 / 9.3125 |
| 512 | shift | 10 | 4.021 / 3.843 | 4.4% | 42.75 / 40.75 | 10.3125 / 10.3125 |
| 512 | shift | 12 | 3.954 / 3.446 | 12.8% | 41.75 / 35.75 | 12.3125 / 12.3125 |
| 512 | shift | 14 | 3.558 / 2.993 | 15.9% | 36.75 / 29.75 | 14.3125 / 14.3125 |
| 512 | shift | 16 | 2.533 / 2.383 | 5.9% | 22.75 / 20.75 | 16.3125 / 16.3125 |
| 512 | shift | 17 | 2.074 / 2.091 | -0.8% | 17.75 / 17.75 | 17.3125 / 17.3125 |
| 1024 | cycle | 20 | 20.459 / 13.738 | 32.9% | 161.5 / 161.5 | 20.375 / 20.375 |
| 1024 | cycle | 24 | 18.832 / 13.813 | 26.7% | 161.5 / 161.5 | 24.375 / 24.375 |
| 1024 | cycle | 28 | 18.319 / 13.538 | 26.1% | 149.5 / 149.5 | 28.375 / 28.375 |
| 1024 | cycle | 32 | 14.550 / 10.072 | 30.8% | 113.5 / 113.5 | 32.375 / 32.375 |
| 1024 | cycle | 36 | 10.437 / 7.417 | 28.9% | 77.5 / 77.5 | 36.375 / 36.375 |
| 1024 | cycle | 40 | 6.635 / 4.648 | 29.9% | 41.5 / 41.5 | 40.375 / 40.375 |
| 1024 | hot | 20 | 13.727 / 8.648 | 37.0% | 109.5 / 101.5 | 20.375 / 20.375 |
| 1024 | hot | 24 | 10.884 / 8.191 | 24.7% | 85.5 / 93.5 | 24.375 / 24.375 |
| 1024 | hot | 28 | 10.531 / 7.106 | 32.5% | 69.5 / 69.5 | 28.375 / 28.375 |
| 1024 | hot | 32 | 8.647 / 6.072 | 29.8% | 57.5 / 57.5 | 32.375 / 32.375 |
| 1024 | hot | 36 | 7.602 / 5.479 | 27.9% | 49.5 / 49.5 | 36.375 / 36.375 |
| 1024 | hot | 40 | 6.721 / 4.818 | 28.3% | 41.5 / 41.5 | 40.375 / 40.375 |
| 1024 | burst | 20 | 10.153 / 10.156 | -0.0% | 121.5 / 121.5 | 20.375 / 20.375 |
| 1024 | burst | 24 | 10.191 / 9.425 | 7.5% | 121.5 / 113.5 | 24.375 / 24.375 |
| 1024 | burst | 28 | 10.743 / 8.260 | 23.1% | 113.5 / 97.5 | 28.375 / 28.375 |
| 1024 | burst | 32 | 8.312 / 6.947 | 16.4% | 89.5 / 73.5 | 32.375 / 32.375 |
| 1024 | burst | 36 | 6.459 / 5.822 | 9.9% | 65.5 / 57.5 | 36.375 / 36.375 |
| 1024 | burst | 40 | 4.624 / 4.684 | -1.3% | 41.5 / 41.5 | 40.375 / 40.375 |
| 1024 | shift | 20 | 8.661 / 8.695 | -0.4% | 101.5 / 101.5 | 20.375 / 20.375 |
| 1024 | shift | 24 | 8.734 / 8.112 | 7.1% | 101.5 / 93.5 | 24.375 / 24.375 |
| 1024 | shift | 28 | 9.439 / 7.723 | 18.2% | 97.5 / 81.5 | 28.375 / 28.375 |
| 1024 | shift | 32 | 7.774 / 6.468 | 16.8% | 81.5 / 65.5 | 32.375 / 32.375 |
| 1024 | shift | 36 | 6.180 / 5.568 | 9.9% | 61.5 / 53.5 | 36.375 / 36.375 |
| 1024 | shift | 40 | 4.625 / 4.626 | -0.0% | 41.5 / 41.5 | 40.375 / 40.375 |

```bash
cargo build --locked --release -p tensor-engine-cuda --example budget
taskset -c 2 target/release/examples/budget --weight-frequency > target/weight-frequency.csv
python3 benchmarks/cuda-budget/weights.py --frequency benchmarks/cuda-budget/weight-bytes.csv.gz target/weight-frequency.csv
```

For offline analysis use `benchmarks/cuda-budget/weight-frequency.csv.gz`
as the final argument.
