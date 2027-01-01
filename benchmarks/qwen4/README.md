# Qwen4 benchmarks on Apple M4 Pro

See the [Qwen4 example](../../tensor-engine-llm/examples/qwen4/README.md#measure-prompt-and-decode-speed)
for the timing command and input format.

## Resident fusion and packed weights

The [M4 Pro trials](resident-metal.csv) compare the Metal build in #228
(`c664c1e`, before the CI-only fix) with resident expression fusion,
indexed column products and parallel reductions. The default uses
Float32. The optional 96 MiB cache packs weights as BF16 and keeps
activations in Float32. Both configurations use a 512 MiB device budget.

| Prompt | Mode | Prefill tok/s | Decode tok/s |
| ---: | --- | ---: | ---: |
| 32 | Before | 6,418 | 453 |
| 32 | Float32 | 8,821 | 760 |
| 32 | BF16 cache | 6,670 | 826 |
| 32 | [Saved llama.cpp Metal](metal-vector.csv) | 12,254 | 872 |
| 128 | Before | 16,052 | 399 |
| 128 | Float32 | 23,243 | 686 |
| 128 | BF16 cache | 19,771 | 781 |
| 128 | Saved llama.cpp Metal | 30,820 | 834 |

Rates use median phase durations after discarding the first of every
six runs. Each TE mode has 10 warm runs at 32 tokens and 40 at 128.
The saved reference has five warm runs per length. Float32 has the
fastest TE prefill at both lengths. Packing helps decode but slows
prefill relative to Float32.

Build the Qwen4 example at both revisions with
`cargo build --locked --release -p tensor-engine-llm --example qwen4 --features qwen4,metal`
and keep a copy of each executable. From the repository root run

```sh
python3 benchmarks/qwen4/resident_metal.py "$WIDE" "$BEFORE" "$AFTER" /tmp/metal-trials.csv
```

The two-layer synthetic Wide fixture uses a fixed 16-token continuation.
All 17 predicted IDs per run matched the saved reference, including cold
runs (1,020 checks per mode across 34 distinct positions). This checks
top-1 predictions on fixed inputs. It does not establish bitwise logit
equality or full-model performance.

### ROCm correctness

[PantheonSim predictions](resident-rocm.csv) on MI300X and RX 6900 XT
matched the saved #228 CUDA BF16 predictions at all 68 positions across
both profiles and prompt lengths. The runs used PantheonSim 0.2.3,
ROCm 6.4.3, rocBLAS disabled and the same 512 MiB budget and 96 MiB
cache. Simulator wall times are excluded. With the simulator configured
as in [CI](../../ci/pantheonsim.sh), run for each profile

```bash
cargo build --locked -p tensor-engine-llm --features qwen4,rocm --example qwen4
for n in 32 128; do
    ids=()
    for ((i=0; i<n+16; i++)); do ids+=($(((4+i*17)%8191))); done
    TE_QWEN4_BF16_MIB=96 benchmarks/performance/on-black target/debug/examples/qwen4 \
        "$WIDE" "${ids[*]}" --ids --device rocm --device-mib 512 --bench "$n" 1
done
```

## Layer-major prefill on Metal

[Paired measurements](metal-prefill.csv) use the two-layer synthetic Wide
fixture, a 512 MiB device budget and the same fixed 16-token continuation.
Compare the sequential build at 626a781 with layer-major prefill using
ordinary graph operations. Rates are tokens/s from median durations of
runs 2–6. The [saved llama.cpp reference](metal-vector.csv) uses the
same token IDs. All 204 predictions across both lengths and six runs
agreed. The two prompts account for 34 distinct prediction positions.

| Prompt | Sequential prefill | Layer-major prefill | Speedup | Sequential decode | Layer-major decode | llama.cpp prefill / decode |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 668 | 4,058 | 6.07× | 394 | 398 | 12,254 / 872 |
| 128 | 673 | 5,269 | 7.83× | 382 | 383 | 30,820 / 834 |

At 128 tokens, submissions across six complete runs including decode
fell from 11,388 to 2,532. The final device weight cache grew from
229,754,432 to 286,802,048 bytes. Process counters repeat on each
sample row. They are cumulative within one process.

A [separate Metal trace](metal-prefill-trace.csv) uses
`TE_METAL_TIMELINE=1` with three runs at 128 tokens. Each prefill ends
at the first four-byte prediction download. In the two warm runs,
command buffers fell from 5,046 to 454 and summed host wait time from
68.0 to 4.9 ms. Uploads fell from 17,574,912 to 7,163,524 bytes.
The first cold upload grew from 213 to 257 MB. Grouping routes added
four host reads totaling 1,016 bytes per prefill. Command-buffer GPU
intervals may overlap. Their sum is not wall time.

### Implications for general graph execution

Independent projections can share one matrix product across many rows.
Keep the loop-carried state updates ordered. Collecting their outputs
through `GraphBuilder::concat_many` builds a balanced tree with logarithmic
depth. For 32 equal pieces this copies 160 pieces across all joins,
compared with 527 for appending one piece at a time. This is a structural
bound, not an isolated timing measurement.

The next reusable operation to investigate is grouping rows by device
indices and restoring original order after grouped matrix products.
The current host grouping forces a synchronization per chunk and layer.
The measurements apply to a fixture with terminal indexed attention.
They do not establish performance on the streamed 35B checkpoint.

## Matrix-vector kernels and prompt execution

The [paired M4 Pro measurements](metal-vector.csv)
use the Wide synthetic fixture described below. Each entry gives prompt /
decode tokens per second from the median durations of runs 2–6. The
baseline is the Qwen4 client using the resident pipeline at `2d01562`.
Each run ends with the same 16 fixed continuation tokens.

| Prompt | Pipeline baseline | Optimized TE Metal | llama.cpp Metal |
| ---: | ---: | ---: | ---: |
| 32 | 257.6 / 222.4 | 677.1 / 390.9 | 12,254 / 871.7 |
| 128 | 228.7 / 219.5 | 635.2 / 355.8 | 30,820 / 834.4 |

All greedy IDs agreed. At 128 tokens TE Metal improved by 2.78× on the
prompt and 1.62× on decode. Metal now uses SIMD reductions for matrix-vector
products and finds reusable buffers by capacity. The prompt path queues
multiple tokens and skips unused final-layer outputs. llama.cpp processes
prompt tokens in a batch, which remains a substantial advantage.

A separate Metal trace with three 128-token runs showed two hidden
convolution history downloads per input token in the baseline. The new
path constructs the next history in its own device buffer. Across all
three runs, the only downloads were the 51 four-byte predictions.

## Original measurements

The [M4 Pro timings](metal.csv) use six repeats.
The table gives median prompt / decode tokens per second for runs 2–6,
excluding model loading and sequence reset. The llama.cpp reference uses
the [Granite benchmark harness](../granite/llama.cpp)
with one CPU thread and Flash Attention disabled. Its CPU path also
performs an unreported warm-up. TE processes prompts token by token.
llama.cpp batches the prompt. Both include greedy selection.

| Synthetic fixture | Prompt | TE CPU | TE Metal | llama.cpp CPU | llama.cpp Metal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | 32 | 4,893 / 4,717 | 258 / 232 | 42,697 / 15,366 | 21,726 / 1,042 |
| Tiny | 128 | 4,994 / 4,867 | 249 / 227 | 53,746 / 15,443 | 76,956 / 1,137 |
| Wide | 32 | 110 / 83 | 146 / 125 | 1,402 / 234 | 12,241 / 818 |
| Wide | 128 | 108 / 82 | 144 / 125 | 1,844 / 233 | 33,318 / 821 |

Wide was a local two-layer random checkpoint with 1,024 hidden units,
eight experts per layer, two active experts and an 8,192-token vocabulary.
Its input IDs used modulus 8,191. Both fixtures fit in memory. Neither
measures full-model throughput or the cost of streaming from disk.

In a separate trace of wide decode after 32 prompt tokens, Metal executed
about 23 command buffers per token. GPU intervals averaged 0.73 ms per
token. A separate host profile found 42% of main-thread samples waiting
for command buffer completion. Set `TE_METAL_TIMELINE=1` to collect trace
intervals on stderr. Trace collection adds overhead.

## Retest with develop at 5df4a24

The [repeat measurements](metal-5df4a24.csv)
use the same local Qwen4 code on both base revisions. For the wide fixture
and 128 prompt tokens, the new six-run sweep measured 144.9 prompt and
125.3 decode tokens/s on Metal. llama.cpp Metal measured 33,127 and 845.

A separate comparison alternated the two release binaries in four pairs,
reversing order each pair. Each process ran three times. Across the eight
warm runs per binary, median prompt / decode rates were 143.4 / 126.6
tokens/s before the merge and 144.2 / 123.2 after it. Variation between
runs exceeded the difference. The dense Metal kernels added in this
revision are specific to Granite. Qwen4 still uses the shared TE backend.

## Resident pipeline on Metal

The [paired measurements](metal-2d01562.csv)
compare the Wide fixture on the same M4 Pro with and without the
[resident pipeline](../performance/README.md#resident-graph-chains-on-metal).
The table gives prompt / decode tokens per second, using median elapsed
times from runs 2–6. The last column gives median host time waiting for
Metal completion per decode token in separate trace runs 2–4.

| Prompt | TE before | TE pipeline | llama.cpp Metal | TE wait before → after |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 149.5 / 129.5 | 253.0 / 221.6 | 9,744 / 748 | 3.41 → 1.06 ms |
| 128 | 146.9 / 127.6 | 237.8 / 196.3 | 33,118 / 837 | 3.51 → 1.19 ms |

At 128 tokens the pipeline reused 15,088 plans in 15,960 graph submissions.
The predicted IDs agreed across all three implementations. Both builds reported
408 bytes of predictions across six runs. These earlier counters excluded
the convolution history transfers identified in the later Metal trace.
