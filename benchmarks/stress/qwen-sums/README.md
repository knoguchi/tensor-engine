# Fused short sums on CUDA

A short sum used to interpret the input expression for every term and
the consumer for every result. The three new register programs evaluate
a gated dot product, the same product added to a pair of residuals, or
a scaled sum of gated values. They match exact dependencies and the sum
boundary. Length, strides, starts and coefficients remain dynamic.
Each product rounds to Float32, the sum accumulates in order in Float64,
and the consumer receives the rounded Float32 result. Other expressions
continue to use the existing dispatch. No model name or fixed width is
part of the selection.

## Qwen4 Wide

Black, RTX 4070 Ti SUPER, P-core 8. [#268](../qwen-replay/README.md#wide-comparison-with-llamacpp)
provides the saved TE and llama.cpp baselines. The same two-layer synthetic
fixture, input IDs, 512 MiB device budget, optional 96 MiB BF16 cache and
16 fixed continuation tokens were used here. Rates are tokens/s.

| Prompt | BF16 + PTX | #268 saved | Current sweep | Saved llama.cpp |
| ---: | --- | ---: | ---: | ---: |
| 32 | Prefill | 29,555 | 22,955 | 33,655 |
| 32 | Decode | 1,944 | 1,511 | 1,951 |
| 128 | Prefill | 79,424 | 81,533 | 95,270 |
| 128 | Decode | 1,872 | 1,942 | 1,976 |
| 128 | Prefill with TE replay | 76,754 | 77,569 | 95,270 |
| 128 | Decode with TE replay | 1,904 | 1,968 | 1,976 |

The [sweep](summary.csv) pools five warm sequences per process across two
rounds at 32 and eight rounds at 128. A preliminary run overlapped another
GPU benchmark and was excluded. The replacement sweep retained all
[observations](wide.csv). At 32 the two BF16 + PTX processes differed
substantially. Median decode took 13.56 and 7.63 ms respectively. The
22% drop against the archive did not reproduce in alternating controls.
At 128 the BF16 path without PTX was also slower than saved by 2.48%
in prefill and 1.29% in decode.

## Alternating control

We alternated the original #268 binary and the new binary for eight
rounds to check the variable timings. [Rates](paired.csv) convert the
median of process medians. Changes are medians of eight within-round
speed ratios, so they can differ from the ratio of the displayed rates.

| Prompt | BF16 + PTX | #268 control | Current | Paired change | Faster rounds |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Prefill | 30,141 | 31,577 | +4.06% | 6/8 |
| 32 | Decode | 1,966 | 2,059 | +4.14% | 6/8 |
| 128 | Prefill | 82,406 | 85,727 | +4.61% | 7/8 |
| 128 | Decode | 1,916 | 1,980 | +3.68% | 7/8 |

Without PTX the paired 128-token BF16 changes were +4.50% and +3.33%.
The [controls](control.csv) show considerable variability. There is no
clear decode lead over llama.cpp. The saved llama.cpp binary was not rerun.

All 11,016 predictions from the new binary matched #268 at the same
precision, including cold runs. The BF16 difference at decode step 7
with 32 inputs and the llama.cpp difference at step 5 with 128 inputs
remain. Matching predictions do not establish bitwise logit equality.

## Nsight Systems

[Kernel measurements](kernels.csv) use the same NVTX phase boundaries
and two warm 128-token prompts with 32 total decode steps. Sum GPU
durations in microseconds per prompt or decode step with BF16 + PTX.

| Kernel family | Prefill #268 → current | Decode #268 → current |
| --- | ---: | ---: |
| expression_post_sum | 111.89 → 0 | 36.25 → 0 |
| expression_register_sum | 39.63 → 74.96 | 0 → 17.28 |
| Both short sum kernels | 151.52 → 74.96 | 36.25 → 17.28 |
| All kernels | 1,225.83 → 1,140.97 | 423.98 → 402.27 |

The same eight prefill and seven decode short sums now use register
kernels. Total launch counts stayed at 206 and 152.75 per phase on
average. The combined row includes three pre-existing register sums
in prefill. [Detail](detail.csv), [phase totals](trace.csv) and
[families](families.csv) retain the four configurations.

Run `python3 report.py` here to verify predictions and regenerate the
tables. To reimport raw logs, pass the sweep and control directories in
that order. File names use PROMPT-ROUND-MODE.out and
PROMPT-ROUND-MODE-VERSION.out with matching .err affinity logs.
To reimport Nsight SQLite exports from a directory, run
`python3 ../qwen-cuda/analyze.py DIRECTORY fp bf bfptx bfptxgraph`.
