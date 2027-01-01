# CUDA allocation audit for Qwen4 Wide

The [fixed two-layer Wide fixture](../../replay/qwen4/README.md) stopped
growing its resident pool after the second sequence at both lengths.
No allocator change was necessary. The first sequence populates the
weight cache and retains its entries across resets. The next sequence
runs with that cache already resident. Its larger peak was also present
in the [saved #231 samples](../../bindings/models/qwen4.csv).

| Prompt | Sequence 1 allocations | Sequence 2 | Each of 3–6 | Reuses per sequence, 3–6 | Peak pool bytes | NVML peak MiB | #231 ms | Audit ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 323 | 7 | 0 | 2,748 | 329,650,616 | 544 | 13.315 | 13.648 |
| 128 | 273 | 10 | 0 | 2,896 | 361,666,112 | 576 | 14.793 | 14.832 |

Both peak metrics match #231. Timings are independent observations
of the same execution policy. This audit adds counters outside the
timed intervals. Both timing series report the median of prefill plus
16 fixed decode steps over the five warm sequences in each process.
Two processes at 32 tokens and eight at 128 give 10 and 40 warm samples.
All 1,020 timed prediction IDs including cold starts and 204 separate
memory-trial IDs matched the archived TE predictions.

[Per-sequence samples](trials.csv) report new physical allocations and
reuse deltas. Peak pool bytes are cumulative. Round zero is reserved for
the separate NVML trial. Its process peak repeats across the six rows.
Timing processes were repeated in isolation after concurrent diagnostics.
Only the isolated timing samples are included.

[Separate Nsight Systems traces](driver.csv) compared one sequence with
six. The count of cuMemAllocAsync rose from 326 to 333 and from 276
to 286. Those increases exactly match the additional pool allocations.
The three cudaMalloc calls and one cuMemHostAlloc call per process stayed
constant. Runtime and driver calls can overlap, so keep the APIs separate.
These are allocation requests and do not measure physical driver pages.

## Reproduce

Run from the repository root on black (RTX 4070 Ti SUPER, logical
P-core 8, Nsight Systems 2025.5.2). Use the Wide fixture under wide/
and an unused destination. CUDA region replay is enabled, with a
512 MiB budget and the optional BF16 cache disabled.

```sh
cargo build --locked --release -p tensor-engine-llm --features cuda,qwen4 --example qwen4
python3 benchmarks/stress/allocations/qwen4/run.py target/qwen-allocation-audit
```
