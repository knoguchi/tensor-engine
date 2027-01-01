# CUDA allocation audit

GeForce RTX 4070 Ti SUPER on black, driver 595.112.13, P-core 8. The
CUDA code in #231 and #232 was the same. The default C API direct path
used a new allocation for each output. Region replay already enabled
the stream-local pool. Direct submission on a TE-owned CUDA stream now
uses the same bounded allocation mechanism without requiring graph capture.

## Direct execution before and after

Median milliseconds per trajectory. Allocation counts include startup.
Sampled process VRAM and TE temporary peaks stayed unchanged. All
21,479,424 sampled values agreed exactly.

| Fixture | Steps | Previous ms | Current ms | Change | Driver allocation calls | Process peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wind | 256 | 50.840 | 49.644 | −2.35% | 39,443 → 24 | 254 |
| Wind | 4096 | 559.557 | 541.315 | −3.26% | 229,388 → 24 | 254 |
| Weather | 1200 | 2777.170 | 2660.258 | −4.21% | 391,244 → 75 | 264 |
| Weather | 2400 | 5555.579 | 5311.824 | −4.39% | 782,444 → 75 | 264 |

Wind counts cover 11 short or four long trajectories per process, including
a warm-up. Weather counts cover one trajectory with four models. The last
weather allocation moved from just before the end to the first 139 stream
synchronizations at both lengths. Synchronization counts themselves did
not change. The number of allocation calls is independent of the number
of steps in these cases. It does not measure physical pages committed by
the CUDA driver.

The [original replay controls](physics/controls.csv) used 25 allocations
for wind and 84 for weather at both lengths. We left replay unchanged.
The [timed trials](physics/trials.csv), [counters and peak bytes](physics/results.csv)
cover direct submission. The driver observer and NVML sampling each ran
in separate processes outside the timed trials.

## Unchanged model controls

The C adapter does not participate in either model. Use the
[saved #231 measurements](../bindings/README.md) to check the independently
measured medians. The differences are run-to-run variation. There is no
before-and-after allocation series for the models because #231 did not
record allocation counts.

| Model | Prompt | Saved ms | Audit ms | Driver calls in six sequences | Process peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Granite | 128 | 174.364 | 174.338 | 264 | 1638 |
| Granite | 4096 | 347.758 | 347.036 | 264 | 2246 |
| Qwen4 Wide | 32 | 13.315 | 13.648 | 333 | 544 |
| Qwen4 Wide | 128 | 14.793 | 14.832 | 286 | 576 |

[Granite](granite/README.md) allocated before its first kernel.
[Qwen4](qwen4/README.md) grew its pool on the second sequence by
seven or ten allocations, then needed zero more for sequences three
through six. Both matched every saved prediction. The table counts
driver calls only. The three CUDA runtime calls seen by Nsight Systems
are reported separately in each model report to avoid double counting.

## Field reproduction

Use the same [simulation fixtures](../replay/physics/README.md), Python
with NumPy, and CUDA with CUPTI. Build each revision separately with
`cargo build --locked --release -p tensor-engine --features cuda`.
Run from the repository root. For the previous build, copy the
`benchmarks/stress/allocations/physics` directory to the #232 checkout.
Use fresh, distinct absolute output directories on the same machine.

```sh
dir=benchmarks/stress/allocations/physics
# Run on the previous build.
"$dir/run.sh" "$BEFORE"
# Optional replay diagnostic on the same build.
TE_CUDA_REGION_REPLAY=1 python3 "$dir/measure.py" probe
# Run on the new build.
"$dir/run.sh" "$AFTER"
python3 "$dir/compare.py" "$BEFORE" "$AFTER"
```

The [CUPTI observer](physics/observe.c) counts successful device
allocation API exits, including asynchronous variants. Host allocations
are excluded. The [comparison](physics/compare.py) checks the saved
checkpoints, verifies direct submission and joins measurements by case
and step count. NVML sampling at about 1 ms can miss short peaks.
