# Granite adaptive CUDA replay

Granite 3.1 1B A400M Q8_0 on black, RTX 4070 Ti SUPER, P-core 8,
6 GiB session budget. All modes reserve identical buffers. Direct
submits kernels individually. Eager (`cuda`) captures both shapes in
preparation. Adaptive submits each shape directly once, then captures
on the next occurrence between input upload and prediction readback.
This uses Granite's own stable bindings and RowGraphs, independently
of the general ResidentPipeline.

| Prompt | Mode | Setup ms | Prefill ms | 128 decode steps ms | Total ms | Captures | Replays | Invalidations |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Direct | 0.101 | 4.728 | 194.904 | 199.641 | 0 | 0 | 0 |
| 128 | Adaptive | 0.104 | 4.525 | 169.826 | 174.353 | 2 | 770 | 0 |
| 128 | Eager | 2.055 | 4.525 | 169.820 | 174.344 | 2 | 772 | 0 |
| 4096 | Direct | 1.305 | 58.171 | 315.374 | 373.718 | 0 | 0 | 0 |
| 4096 | Adaptive | 1.342 | 57.510 | 289.978 | 347.489 | 2 | 770 | 0 |
| 4096 | Eager | 3.501 | 58.165 | 290.093 | 348.325 | 2 | 772 | 0 |

[Trials](trials.csv) report six runs per configuration. Setup runs once
before the first sequence. Phase and total times are independent medians
of runs 1–5 after discarding run 0. They include adaptive capture of
the prompt on run 1. Each total excludes setup. Counters include run 0
and exclude the first launch of each graph from replays. Adaptive
captures only decode in the first sequence. One-off shapes cost no
graph. Invalidations stay at zero because the plan owns all bindings
and resets only the valid KV length.

Adaptive cuts warm time by 12.7% and 7.0% against direct. Warm totals
are within 0.3% of eager replay. All 4,644 top-1 predictions across the
36 timed sequences match the [saved direct CUDA IDs](../../baseline/predictions.csv).
The 128-token CUDA reference already differs from CPU at two positions.

Peak TE allocations for weights, KV, inputs, output and scratch are
1,454,564,312 bytes at 128 and 2,113,204,440 bytes at 4096 in every
mode. These exclude driver memory. A [separate NVML trial](memory.csv)
samples the CUDA process approximately every millisecond. Its observed
peak grows from 1,630 to 1,638 MiB at 128 and from 2,238 to 2,246 MiB
at 4096 for adaptive versus direct. Eager and adaptive have the same
sampled peak. Brief spikes between samples may go undetected.

## Reproduction

From the repository root on black with the standard stress fixture in
`model/` (weights.bin SHA-256
`647eb0fb183483e336d008983916dbc9723555e80009fcac8a43731157802670`),
run

```sh
cargo build --locked --release -p tensor-engine-llm --features cuda \
  --example stress_granite --example granite_replay
benchmarks/performance/on-black target/release/examples/granite_replay --check
python3 benchmarks/stress/replay/granite/run.py --memory
```
