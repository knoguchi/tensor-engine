# Metal dispatch plans and buffer reuse

Apple M4 Pro, release builds based on develop e78c8d6. Compare the
existing plan and buffer pool with persistent dispatch bindings enabled.
Times are median milliseconds per sequence or trajectory. Positive
changes mean longer execution. Peak Metal buffer bytes were identical
in both modes. Counts cover physical Metal buffer allocations over a
process or trajectory, including initialization.

| Workload | Tokens or steps | Previous ms | Persistent ms | Change | Allocations, previous → persistent | Peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite | 128 | 803.754 | 705.452 | −12.23% | 260 → 260 | 1,457,304,240 |
| Granite | 4096 | 2606.154 | 2532.732 | −2.82% | 260 → 260 | 2,156,855,088 |
| Qwen4 Wide | 32 | 26.775 | 28.099 | +4.95% | 314 → 314 | 327,937,324 |
| Qwen4 Wide | 128 | 30.275 | 30.801 | +1.73% | 244 → 244 | 350,188,208 |
| Wind | 256 | 64.983 | 56.804 | −12.59% | 16 → 16 | 5,406,828 |
| Wind | 4096 | 787.182 | 787.268 | +0.01% | 16 → 16 | 5,406,828 |
| Weather | 1200 | 2114.120 | 2034.699 | −3.76% | 18,072 → 86 | 1,376,264 |
| Weather | 2400 | 3941.850 | 3675.613 | −6.75% | 36,072 → 86 | 1,376,264 |

All 4,728 prediction IDs agreed with the archived Metal references.
All 21,479,424 sampled field values agreed across modes. See the
[model trials](models/README.md) for combined prefill and decode timing,
process memory and prediction checks. The [field trials](physics/README.md)
cover per-call temporary memory and sampled trajectory comparisons.
Granite measures all dedicated model buffers. Other cases measure the
graph pool, excluding driver and other non-pool allocations. Neither
metric represents the entire process footprint.

## Interpretation

* Granite already binds its own allocations. Both runs execute identical
  code. Timing differences in this control illustrate the variation
  between processes.
* Qwen4 Wide used 6,120 cached plans per process. Both lengths had
  slower pooled medians and split evenly across four paired trials.
  Keep dispatch reuse opt-in.
* Wind reused the preferred physical slot on 25,345 and 147,450
  dispatches respectively. Only the short trajectory ran faster.
* Weather alternates stages. Releasing idle storage on each finish
  caused repeated allocations. Retaining the pool within the device
  budget removed this churn. No preferred-slot hits occurred because
  allocations served different operations between visits. Reuse of
  pool capacity and reuse of an exact binding are distinct effects.

The [hardware tests](../../../tensor-engine-metal/tests/resident_pool.rs)
exercise changed inputs, tail batches, retained results, views and
budget cuts. Dispatch plans store geometry and parameters. They bind
live buffers at encode time and never retain an encoder across commands.
