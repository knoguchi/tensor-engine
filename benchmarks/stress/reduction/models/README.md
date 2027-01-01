# Reduction fusion in resident model inference

## Qwen4 Wide

Both backends executed 702 fused reductions and removed 702 dispatches
over six sequences at each prompt length. The graph buffer pool peaked
8,192 bytes lower in all four comparisons. All 1,632 Metal and 2,040
CUDA token predictions, including the cold sequences, matched the
respective saved TE predictions exactly.

| Backend | Prompt | Previous ms | Fused ms | Change | Launches per process | Peak pool bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Metal | 32 | 25.089 | 24.671 | −1.67% | 16,014 → 15,312 | 327,937,324 → 327,929,132 |
| Metal | 128 | 28.590 | 27.452 | −3.98% | 16,872 → 16,170 | 350,188,208 → 350,180,016 |
| CUDA | 32 | 13.370 | 13.401 | +0.23% | 16,452 → 15,750 | 329,650,616 → 329,642,424 |
| CUDA | 128 | 14.846 | 14.898 | +0.35% | 17,412 → 16,710 | 361,666,112 → 361,657,920 |

The [Nsight Systems breakdown](kernels.csv) includes kernels executed
inside CUDA Graphs. At both lengths, 702 fewer `expression_register_map`
and 702 fewer `expression_register_sum` kernels correspond to 702 new
`expression_post_sum` launches. The count inside CUDA Graphs fell
from 3,219 to 1,928. The count outside graphs rose by 589. The overall
kernel reduction did not translate into a CUDA timing gain. Both
slowdowns were smaller than the observed run-to-run spread.

Metal counts TE compute dispatches from the device trace. The 438 and
540 additional MPS products at 32 and 128 tokens respectively remained
unchanged. Metal does not expose the internal MPS launches here.
Compare launch counts within each backend.

### Method

The synthetic two-layer Float32 Wide fixture uses a 512 MiB budget,
Metal persistent bindings or CUDA region replay, and 16 fixed decode
steps. Prompt and decode times are summed per sequence and the median
excludes the first sequence in each process. The [summary](qwen.csv)
includes the warm range. The [Metal baseline](metal-off.csv) and
[Metal fused](metal-on.csv) each use four processes per length. The
[CUDA baseline](cuda-off.csv) and [CUDA fused](cuda-on.csv) each use
two processes for 32 tokens and eight for 128. Each row repeats the
launch counts for a complete six-sequence process. CUDA launches come
from separate profiled runs. Timing runs used the unprofiled binary.
The off runs preceded the on runs, so system load and clock changes
can affect small differences.

A second [off](recheck-off.csv) and [on](recheck-on.csv) check followed
the Metal change to compensated sums for bare reductions. All 1,632
additional predictions, dispatch counts and peak capacities matched the
first series. We kept these validation runs separate from the table.
Warm times ranged from 65 to 215 ms off and 27 to 246 ms on, unlike
the original 24–45 ms and 23–31 ms ranges. Other GPU tests overlapped this check.

An isolated [off](solo-off.csv) and [on](solo-on.csv) repeat after
those tests finished gave 24.913 → 24.900 ms at 32 tokens and
28.005 → 26.778 ms at 128. Dispatch counts, peaks and predictions
agreed with the first run. The 128-token median dropped about 4%
in both isolated series. The short case was effectively flat in the
repeat.

## Granite control

Granite runs dedicated prepared kernels on both devices. The new graph
matcher is never invoked. One control series per backend covers both
policies. Granite prefill plus 128 fixed decode steps uses the median
of five warm sequences. The [controls](granite.csv) count launches
across all six sequences. The 1,548 prediction IDs on each backend
matched its saved TE reference.

| Backend | Prompt | Median ms | Launches | Peak TE buffer bytes |
| --- | ---: | ---: | ---: | ---: |
| Metal | 128 | 809.353 | 299,454 | 1,457,304,240 |
| Metal | 4096 | 2,421.169 | 299,454 | 2,156,855,088 |
| CUDA | 128 | 174.338 | 282,792 | 1,454,564,312 |
| CUDA | 4096 | 347.036 | 282,792 | 2,113,204,440 |

Metal was rerun on the M4 Pro. CUDA uses the [#233 timings and memory](../../allocations/granite/audit.csv)
and new graph-node traces on black's RTX 4070 Ti SUPER, P-core 8.
Granite measures dedicated TE allocations and Qwen4 measures graph pool
capacity. Neither covers driver overhead.

## Reproduce

Use the [standard fixtures](../../README.md), Python 3.11 or newer and
a fresh destination. On macOS install gguf. On black install Nsight
Systems, keep the exported Granite model in `model/` and use the CUDA
environment from the [allocation audit](../../allocations/README.md).

```sh
# Choose metal on macOS or cuda on black.
cargo build --locked --release -p tensor-engine-llm --features "$BACKEND,qwen4" --example qwen4 --example stress_granite
dir=benchmarks/stress/reduction/models
python3 "$dir/qwen.py" target/reduction-models off --wide "$WIDE"
python3 "$dir/qwen.py" target/reduction-models on --wide "$WIDE"
# Metal control
python3 "$dir/granite.py" "$GRANITE_GGUF"
# CUDA control and kernel breakdown
python3 "$dir/granite.py" target/reduction-models
python3 "$dir/kernels.py" target/reduction-models >target/reduction-models/kernels.csv
# Recompute the checked-in summary without running inference.
python3 "$dir/report.py"
```

The off mode sets `TE_DISABLE_REDUCTION_FUSION=1`. The saved baseline
used the preceding implementation with dispatch counters enabled.
