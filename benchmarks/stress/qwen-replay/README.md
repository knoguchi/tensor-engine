# CUDA Graph argument reuse on Qwen4 Wide

The [saved #267 runs](../qwen-plans/README.md) used direct submission.
We kept those measurements and added a #267 replay control to isolate
the effect of stable buffer reuse and skipping the node update pass.

## Warm throughput

| Prompt | Mode | Prefill tokens/s | Decode tokens/s |
| ---: | --- | ---: | ---: |
| 32 | #267 direct, saved | 23,325 | 1,597 |
| 32 | #268 direct | 23,870 | 1,603 |
| 32 | #267 replay | 23,986 | 1,621 |
| 32 | #268 replay | 24,202 | 1,627 |
| 128 | #267 direct, saved | 64,811 | 1,518 |
| 128 | #268 direct | 66,184 | 1,527 |
| 128 | #267 replay | 65,927 | 1,548 |
| 128 | #268 replay | 66,520 | 1,556 |

Against the archive, replay gained 3.76% and 2.64% in prefill and 1.91%
and 2.46% in decode for 32 and 128 tokens respectively. Direct execution
also improved across sessions. Comparing replay with replay within each
round gives smaller median gains of 1.10% and 0.70% in prefill and 0.38%
in both decode cases. These small timing differences may include noise.
We measured end-to-end performance and update counts, without isolating
driver call durations.

## Per-process totals with replay enabled

| Prompt | Captures | Replays | Invalidations | Reused nodes | Node updates, #267 → #268 | Peak pool bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 68 | 1,086 | 0 | 3,341 | 2,624 → 53 | 328,917,168 |
| 128 | 85 | 1,154 | 0 | 3,613 | 2,728 → 99 | 359,565,376 |

Only the number of updated nodes changed. Direct submission has zero
captures, replays and invalidations. The pool excludes driver allocations.
[Trials](trials.csv) repeat the same process totals on each of six rows.
Count them once per process. All 3,672 predicted IDs across 216 sequences
matched the archive, including 1,224 IDs from #268 replay.

## Reproduce

Use black's RTX 4070 Ti SUPER and the same Wide GGUF as #267. Build
085b724 in a separate checkout with just the diagnostic `impl Drop for Regions`
from this change appended to `tensor-engine-cuda/src/region.rs`. It reports
binding totals at process teardown. Build both versions with the command
below. Set WIDE to the fixture path and pass the #267 executable path
to the runner from the current repository root.

```sh
cargo build --release --locked -p tensor-engine-llm --features cuda,qwen4 --example qwen4
python3 -B benchmarks/stress/qwen-replay/run.py /path/to/267/qwen4 > benchmarks/stress/qwen-replay/trials.csv
python3 -B benchmarks/stress/qwen-replay/summary.py
```

The runner pins CPU 8, uses FP32 and the default 512 MiB budget, and
balances the three modes over all six permutations. Each process runs one
cold and five warm sequences with 16 fixed continuation tokens. The
[summary](summary.csv) converts median warm durations per process to
throughput after taking the median across processes (five archived,
six new). Paired percentages use the median of within-round duration
ratios. No rounds were discarded.

## Wide comparison with llama.cpp

[Full sweep](rates.csv) and [interleaved PTX comparison](paired.csv)
use TE 52c0097 and llama.cpp d3178706c on the same GPU. The two-layer
synthetic fixture matches [these hashes](../qwen-cuda/inputs.sha256).
Use the same inputs as above, with F32 KV, Flash Attention off and
cuda-native for llama.cpp. In the [raw samples](wide.csv), run zero is
cold and omitted by llama.cpp. Pool the five warm durations per process
across two rounds at 32 and eight at 128, then convert the median to
tokens/s. The full sweep measured PTX separately. The interleaved series
rotated PTX, llama.cpp and PTX with replay.

| Prompt | Mode | Prefill tokens/s | Decode tokens/s |
| ---: | --- | ---: | ---: |
| 32 | bfptx | 27,508 | 1,824 |
| 32 | bfptxgraph | 27,257 | 1,976 |
| 32 | llama | 30,191 | 1,905 |
| 128 | bfptx | 78,520 | 1,888 |
| 128 | bfptxgraph | 75,105 | 1,887 |
| 128 | llama | 89,869 | 1,936 |

Modes fp and bf use FP32 and a 96 MiB BF16 cache respectively. Suffixes
ptx and graph enable TE_PTX=1 and region replay. Mismatch tuples give
the position, archived FP32 ID and observed ID. At 32, BF16 returned
6199 instead of 604 at decode step 7, also reproduced on #267. At 128,
llama.cpp returned 1420 instead of 6043 at decode step 5. Neither PTX
nor replay changed predictions within a precision mode.

[Nsight Systems 2025.5.2](trace.csv) used NVTX phase markers, CUDA graph
node tracing and two warm 128-token sequences following one cold sequence.
[Families](families.csv) average GPU microseconds per prompt or decode
step. [Details](detail.csv) give total nanoseconds per warm sequence.
Include te_expression with fused and grouped_rows_f32 with matrix products.
At 128, PTX reduced prefill expression time from 545 to 439 µs.
