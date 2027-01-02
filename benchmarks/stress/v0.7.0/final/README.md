# v0.7.0 final validation

The candidate contains [#281](https://github.com/knoguchi/tensor-engine/pull/281)
and a CUDA query worker fix. The [same inputs](inputs.sha256) as #263
were used on Mac M4 Pro CPU and Metal, and on black CPU and RTX 4070 Ti
SUPER CUDA. Black runs used logical P-core 8. The final check repeated
both CUDA simulation schedules and the instrumented placement checks
after the fix. The CPU, Metal and direct LLM workloads retain the
measurements from the full four-workload run.

| Check | Result |
| --- | --- |
| Short trajectory comparisons | 312 of 312 within tolerance |
| Long trajectory comparisons | 576 of 624 within tolerance, with the same 48 weather exceptions as #263 |
| Ordered predictions | All 16 cases match #263 on each backend |
| Wind and weather placement | All 20 stage and backend rows match #263, with zero CPU graph operations on GPU paths |
| Conservation | All 16 mass and water records match #263 |

The strict long report still returns a failure. The rows, measured
errors and tolerances of all 48 exceptions match the #263 archive.
Granite 128 retains its two known CUDA prediction differences from CPU,
at decode positions 11 and 110, zero based. Run
`python3 benchmarks/stress/v0.7.0/final/review.py` for the exact archive
checks.

## CUDA queue timing

The release review reproduced slower black CUDA weather execution.
The [initial ABBA control](black-weather-control.csv) measured 5.44 s
at #263 and 5.97 s on the candidate. The increase first appears
with the independent C ABI streams from #273 in the
[revision comparisons](weather-milestones.csv).

The queued worker leases an exclusive stream and already waits before
publishing shared weights and before releasing readers. Its CUDA
context wrapper now skips cudarc's automatic per-buffer event tracking.
Tiled transfers and graph replay keep their explicit ordering.
The [fix control](weather-fix-control.csv) measured 6.04 s before the
fix and 5.42 s after it, with 5.41 s for the old #263 binary in
the same session. Peak host and device bytes match across those runs.
Two concurrent callers still shared one weight allocation and released
it with the model. Cancellation and retry passed, as did the
concurrent weight test with CUDA graph replay enabled.

The [CPU Granite control](black-granite-control.csv) measured
4.36 s → 3.82 s for prefill and 7.68 s → 7.33 s for decode. The noisier
initial CPU prefill comparison used a host with concurrent VM activity
and swapping. The [host snapshots](black-activity.txt) give the
measurement context. Small timing changes require more samples.

## Saved results

- Short schedule [timings](short/timings.csv), [errors](short/errors.csv),
  and [predictions](short/predictions.csv).
- Long schedule [timings](long/timings.csv), [errors](long/errors.csv),
  [conservation](long/drift.csv), [placement](long/placement.csv), and
  [known exceptions](long/failed-checkpoints.csv).
- Use the [common runner](../../README.md#release-validation) to repeat
  the matrix and the [placement probe](../../../performance/cross-platform/simulation_placement.py)
  for untimed long-path stage counts.
