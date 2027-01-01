# Qwen4 benchmarks on Apple M4 Pro

See the [Qwen4 example](../../tensor-engine-llm/examples/qwen4/README.md#measure-prompt-and-decode-speed)
for the timing command and input format.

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
