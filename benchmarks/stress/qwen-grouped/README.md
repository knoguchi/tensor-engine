# Vectorized grouped Float32 products

The CUDA kernel groups up to four matching routes in a 32-choice window.
A 128-thread block now covers 64 columns. Each thread reads four adjacent
weights and uses each activation four times. The eight reduction stripes
and their addition order are unchanged. The 256-thread scalar tile remains
available for small widths, widths with a remainder modulo four, and bank
or output addresses without 16-byte alignment. Neither routing nor output
order requires a host copy.

## Qwen4 Wide on black

RTX 4070 Ti SUPER, P-core 8, the two-layer synthetic Wide fixture and
16 fixed decode inputs. [#269](../qwen-sums/README.md) and
[llama.cpp d3178706c](../qwen-replay/README.md#wide-comparison-with-llamacpp)
were read from the archive. Rates below use the same median of eight
process medians as the #269 control series. The llama.cpp column uses
the archived sweep median across warm calls. All rates are tokens/s.
BF16 refers to a 96 MiB weight cache within 512 MiB. The grouped products
are Float32. PTX specialization is enabled and replay is off.

| Prompt | Phase | #269 control | Current | Change | llama.cpp |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Prefill | 31,577 | 32,471 | +2.83% | 33,655 |
| 32 | Decode | 2,059 | 2,060 | +0.08% | 1,951 |
| 128 | Prefill | 85,727 | 89,950 | +4.93% | 95,270 |
| 128 | Decode | 1,980 | 1,979 | −0.07% | 1,976 |

The [full comparison](summary.csv) also pools all warm durations to
compare with the earlier sweep. At 128 tokens this gives 81,533 → 89,303
prefill (+9.53%) and 1,942 → 1,977 decode (+1.79%). The #269 sweep had
only two processes at 32 and high timing variation. Its 38.45% apparent
prefill gain overstates the difference seen with eight processes. The
replay-enabled 32-token BF16 + PTX decode rate fell 2.55% against the
control series. No grouped launch occurs during decode. These cross-session
differences include system variability.

All 9,792 predicted IDs in [576 sequences](wide.csv) matched #269 at the
same precision, including cold runs. The earlier BF16 difference at decode
step 7 for 32 inputs and the llama.cpp difference at step 5 for 128 remain.

## Nsight Systems

Mean GPU microseconds per 128-token prompt over two warm sequences.
Both grouped launches are included. The separate instrumented run traced
CUDA graph nodes and used NVTX phase markers.

| Mode | Grouped #269 | Grouped current | All kernels #269 | All kernels current |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 193.87 | 130.02 | 1,570.84 | 1,507.13 |
| BF16 | 190.16 | 123.86 | 1,272.98 | 1,203.21 |
| BF16 + PTX | 188.32 | 120.83 | 1,140.97 | 1,048.66 |
| BF16 + PTX + replay | 191.81 | 126.05 | 1,168.44 | 1,102.30 |

[Kernel totals](kernels.csv) show 35.84% less grouped GPU time with
BF16 + PTX. Other kernels and host scheduling also affect wall time.
[Standalone tests](grouped.csv) cover broadcast and independent inputs.
The largest absolute error against the CPU reference was below 0.000007.
Boundary tests also cover duplicate routes, invalid IDs, retry and widths
from 60 through 132.

## Reproduction

Build from the repository root on black and pass the same Wide fixture
as #269. The runner rotates six modes for eight rounds at both lengths.
Each process supplies one cold and five warm runs.

```sh
cargo build --release --locked -p tensor-engine-llm --features cuda,qwen4 --example qwen4
bash benchmarks/stress/qwen-grouped/run.sh /path/to/wide
python3 -B benchmarks/stress/qwen-grouped/report.py logs
```

From this directory, run
`python3 ../qwen-cuda/analyze.py DIRECTORY fp bf bfptx bfptxgraph`
to import matching phase-marked SQLite exports. Run `python3 report.py`
to check predictions and regenerate summaries from the tracked data.
