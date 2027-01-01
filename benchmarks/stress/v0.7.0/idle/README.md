# Black rerun after the heavy workload

Use this run for the #263 black comparison. The [initial results](../README.md)
remain available for investigating contention. The release binaries at
`12233b0`, inputs, driver, sampling schedules and P-core 8 were unchanged.
Mac measurements and the placement probes are from the original run.
The candidate excludes the separate shared-input product work.

## Accuracy

All eight black trajectory files (two backends, two schedules, wind and
weather) matched the initial snapshots byte for byte. Both reports used
the original thresholds. All 312 short comparisons passed. The long test
still fails 48 of 624 comparisons at the same weather checkpoints with
the same errors as #244. All 16 prediction sequences and all conservation
records match. All resource counters except setup time remain unchanged.
The Granite CUDA differences at positions 11 and 110 remain.

## Elapsed time

[All 28 comparisons](comparison.csv) use warm medians. Positive percentages
mean longer elapsed time. Both schedules use the same model measurements.

| Workload | v0.6.0 ms | Initial ms | Rerun ms | vs v0.6.0 |
| --- | ---: | ---: | ---: | ---: |
| CPU wind 4096 | 4172 | 7019 | 4269 | +2.33% |
| CUDA wind 4096 | 547 | 565 | 547 | −0.06% |
| CPU weather 2400 | 4523 | 6146 | 4601 | +1.70% |
| CUDA weather 2400 | 5362 | 5853 | 5285 | −1.44% |

The [host snapshots](activity.txt) record CPU counters, swap page counts
and available memory before and after each stage. The preflight showed
0% GPU activity and about 26 GiB available RAM. Other processes remained
active. The system swapped out 111,719 pages during the matrix of tests,
mostly during the CPU long trajectories. No swap-out occurred between
the start of CUDA model measurements and the end of CUDA simulations.

In the [16 alternating pairs](idle-pairs.csv) of Qwen4 128 on CUDA,
logical CPU 9 activity ranged from 0 to 3.12% with median 0%. Each
process used 20 warm trials after one cold trial. Median paired elapsed
time changed +0.11% for prefill and −0.09% for decode. The substantial
slowdown under contention did not recur.

The short CPU Qwen4 128 run took 11.12% longer for prefill and 18.08%
longer for decode than the archived run. Two additional old/new/new/old
controls ([first](llms1.csv), [second](llms2.csv)) gave +0.01% and −0.25%
using medians across four processes per revision. CUDA 32 changed −0.10%
and less than 0.01% respectively. Use the longer paired sample above for
CUDA 128. No large Qwen4 regression persisted under matched conditions.

The [CPU Granite control](cpu-granite.csv) changed −1.03% for prefill and
+1.46% for decode, one process per revision. The higher historical deltas
(+12.84% and +7.33%) did not recur. This sample cannot rule out small
changes.

## Reproduction

Repeat the [standard protocol](../../README.md#release-validation) on
black. Keep the Mac files. Use [control.py](../control.py) with
`both-qwen` twice and `granite` once. Run [contention.py](../contention.py)
for CUDA 128. Wrap each control with `benchmarks/performance/on-black`.
Run `python3 -B benchmarks/stress/v0.7.0/idle/compare.py` to regenerate
the historical comparison and print paired changes.
