# Cache contention at 4 models, 16 queries and 8 MiB

The original shared cache gave each model a 2 MiB entitlement. The
three models with one query worker each cycled through 24 blocks of
128 KiB. Only 16 blocks fit per model. Their scans missed on every
access and repeatedly replaced entries under the global write lock.
Readers for the fourth model, which had 13 workers, waited for both
the index lock and the worker loading a shared block.

In an instrumented run of the original shared cache at `f624714`, the
slowest 5% of queries for the 13-worker model averaged 528 µs. Waiting
for another reader to finish took 272 µs. Acquiring the read lock took
145 µs and local file loading took 55 µs. Times sum across the eight
reads in each query. See [per-model timing](profile.csv). Each row
uses its own p95 threshold. Performance comparisons below use
uninstrumented builds.

The revised cache estimates recent demand separately for each model.
When replacing an idle resident block from the same model, it can
keep the block with higher demand and serve the incoming read without
retention. A model can still reclaim its reserved share. Per-model
in-flight tables let concurrent queries share one load, including
reads that the cache declines to retain. Retained blocks and in-flight
reservations remain subject to the original byte cap.

## Focused results

Both builds used P-cores 0–15 on black, with the same warmed Qwen4
layout file and workload as the original benchmark. Each build
alternated four paired rounds of private and shared caching. The p95
column gives the median across rounds of the worst per-model p95.
Jain fairness measures per-model query service rates.

| Run | p95 (µs) | Reread (MiB) | Reuse | Jain fairness |
| --- | ---: | ---: | ---: | ---: |
| Private, saved | 121.652 | 1,521 | 0.00% | 0.958 |
| Shared #279, saved | 356.620 | 629.188 | 58.06% | 0.975 |
| Private, paired with original build | 89.875 | 1,521 | 0.00% | 0.997 |
| Shared #279, rerun | 252.448 | 414.813 | 72.02% | 0.955 |
| Private, paired with revised build | 86.673 | 1,521 | 0.00% | 0.998 |
| Shared, revised | 115.769 | 151.625 | 89.60% | 0.880 |

Compared with the rerun of #279, the revised cache cuts worst-model
p95 by 54% and rereads by 63%. All four models improve on their own
p95. The three models with one worker improve from 95–103 µs to 42–46
µs, and their reuse rises from 0% to 66.7%. The 13-worker model still
sets the worst p95 at 116 µs, 34% above the paired private cache's
worst-model p95. The improvement for the quieter models is larger in
relative terms, widening the differences in service rate and lowering
Jain fairness.

A separate full sweep reproduced the improvement at 4 models,
16 workers and 8 MiB. The frequency tracking adds some hit-path
overhead on fully resident workloads. At 4 models, 16 workers and
16 MiB, p95 was 7.45 → 9.13 µs, with zero rereads in both runs.
At 4 models, 4 workers and 8 MiB, p95 was 76.08 → 44.47 µs while
Jain fairness fell from 0.998 to 0.305. See the full sweep
[before](sweep-before.csv) and [after](sweep-after.csv).

## Reproduce

Use the commands in the [original benchmark](../README.md) and pass
`--focus` after the layout file path to measure only this workload.
For `f624714`, reuse the updated benchmark example with `--focus`
and build it against the original runtime. The focused outputs are
[before](before/trials.csv) and [after](after/trials.csv), with
[before](before/model-summary.csv) and [after](after/model-summary.csv)
per-model summaries. The file reads are logical reads against a warm
OS page cache. These latency figures measure host cache operations.
A separate CUDA test on black verified that two Qwen4 sessions share
decoded weights and return matching predictions.
