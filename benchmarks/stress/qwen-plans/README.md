# Dynamic index plan reuse on Qwen4 Wide

The resident pipeline reuses shape inference and fixed extents, and shares
compatible batch programs across model IDs when region replay is disabled.
Every call binds the current inputs, weights and device-generated indices.
The execution plan cache in #266 already tolerated new index values.

## Results

[Trials](trials.csv) use FP32, a 512 MiB budget, 16 continuation steps,
default backend settings and P-core 8 on black. All 2,040 predictions
including cold calls matched the [#266 trials](../qwen-routing/trials.csv).
[Warm throughput](summary.csv) uses the median of five per-process median
durations after excluding the first call of six in each process.
[Cold prefill](cold.csv) is separate.

| Device | Prompt | Prefill tokens/s, #266 → current | Decode tokens/s, #266 → current |
| --- | ---: | ---: | ---: |
| M4 Pro Metal | 32 | 14,170 → 15,698 (+10.79%) | 853 → 897 (+5.15%) |
| M4 Pro Metal | 128 | 35,419 → 37,244 (+5.15%) | 809 → 883 (+9.19%) |
| RTX 4070 Ti SUPER CUDA | 32 | 24,056 → 23,325 (−3.04%) | 1,589 → 1,597 (+0.49%) |
| RTX 4070 Ti SUPER CUDA | 128 | 66,583 → 64,811 (−2.66%) | 1,510 → 1,518 (+0.56%) |

[Plan counters](counters.csv) were identical across all 20 sessions.
Of 2,268 submissions, six were standalone prefix scans outside the plan
cache. #266 did not record misses, so the comparison derives its 2,262
lookups from the [saved graph counts](../qwen-routing/counters.csv) and
one standalone scan per Wide run. The current hit and miss counters
independently confirm this denominator. The scan dispatch counter also
includes operations inside planned graphs and cannot be subtracted in full.

| Per process | #266 | Current |
| --- | ---: | ---: |
| Structural hits | 2,215 | 2,223 |
| Structural misses | 47 | 39 |
| Structural reuse | 97.9222% | 98.2759% |
| Reused shape resolutions | 0 | 2,223 |

The increase is 0.354 percentage points. The larger change is avoiding
repeated descriptor inference on hits. Downloads remain 408 bytes per
process. Tests change GPU-generated TopK scores between calls, alternate
model weights with identical local cache keys, change the ID tensor shape,
repeat IDs and retry after an invalid ID.

## CUDA control

Other CPU work was active on black during this comparison. The historical
drop in CUDA prefill did not reproduce in [eight alternating pairs](paired.csv)
per prompt on the same P-core. The first binary alternates by pair. Both
binaries matched the same predictions. Each percentage below is the median
of eight paired ratios of #266 duration to current duration, minus one.

| Prompt | Warm prefill | Faster pairs | Decode | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| 32 | +0.24% | 5/8 | +1.78% | 7/8 |
| 128 | +2.02% | 8/8 | +2.76% | 8/8 |

Treat 32-token CUDA prefill as essentially unchanged. Historical timing
includes machine variation. This control does not isolate any individual
background process.

## Reproduce

Use the [five-session commands](../qwen-projections/README.md#reproduce)
with the current release-mode example and the same Wide checkpoint.
Combine both hosts' outputs in target/stress/r1 through r5. Run
`python3 -B benchmarks/stress/qwen-routing/compare.py --plans`.
For the optional control on black, set WIDE to the checkpoint directory
and run `TE_BLACK_CPU=8 python3 -B benchmarks/stress/qwen-plans/paired.py /path/to/266/qwen4`.
