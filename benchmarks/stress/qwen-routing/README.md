# Qwen4 Wide resident routing

Compare [five sessions per case](trials.csv) against [#265](../qwen-projections/trials.csv)
using the same FP32 settings, prompt IDs, 16 continuation steps and
512 MiB GPU budget. Each process starts with a cold run. Compute warm
throughput from the median of five session medians, each covering five
warm runs. All 2,040 predictions match, including cold runs.

| GPU | Prompt | Warm prefill (tokens/s) | Warm decode (tokens/s) | Cold prefill (ms) |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro Metal | 32 | 9,970 → 14,170 (+42.13%) | 865 → 853 (−1.32%) | 67.92 → 71.96 |
| M4 Pro Metal | 128 | 30,169 → 35,419 (+17.40%) | 847 → 809 (−4.53%) | 66.35 → 71.69 |
| RTX 4070 Ti SUPER CUDA | 32 | 20,080 → 24,056 (+19.80%) | 1,586 → 1,589 (+0.16%) | 122.86 → 129.43 |
| RTX 4070 Ti SUPER CUDA | 128 | 62,068 → 66,583 (+7.27%) | 1,504 → 1,510 (+0.38%) | 121.85 → 130.93 |

[Warm results](summary.csv) and [cold medians](cold.csv) measure different
tradeoffs. Packing the transposed Float32 expert banks costs time on first
use and adds 24 MiB of decoded Wide weights to the bounded host cache
when both layouts fit. Reusing original weights keeps checkpoint reads at
101,642,800 bytes for 128 tokens. The sequential decode path is unchanged.
The [additional Metal 128 control](metal-pairs.csv) alternated the order
of enabled and disabled routing in eight pairs of fresh processes with
the same binary. Median paired decode throughput changed +1.85%, with
four wins and four losses. The saved-baseline slowdown did not reproduce
consistently. There is no evidence here for a decode speedup.

Each Wide prompt runs two grouped products. They broadcast token rows
across choices for gate/up, then preserve one row per choice for down.
The [counters](counters.csv) cover six runs per process. Downloads fell
from 1,944 to 408 bytes at 32 tokens and from 6,552 to 408 at 128.
That leaves 17 UInt32 predictions per run. Removing row lists and inverse
permutations saves 512 and 2,048 upload bytes per run respectively.
GPU pool high-water marks exclude driver allocations.

## Reproduction

Follow the [#265 commands](../qwen-projections/README.md#reproduce)
with the new binary and default routing. Use P-core 8 on black.
After collecting both hosts under target/stress, run
`python3 -B benchmarks/stress/qwen-routing/compare.py`.
It checks every prediction, the grouped dispatch count, CUDA affinity
and exact logical downloads. For the additional control, alternate
`TE_QWEN4_DEVICE_ROUTES=0` and `1` on Metal at 128 tokens, reversing
order every pair. Compare the median of the eight ratios of disabled
duration to enabled duration.
