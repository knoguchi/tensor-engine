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
