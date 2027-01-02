# CUDA rank-one scan

For a 128-row state with a multiple of eight columns, eight warps stage
adjacent columns together through a padded shared-memory tile. A warp
keeps one state column in registers for the entire sequence. Unrolling
the loop exposes independent loads for subsequent steps. The update
and projection reductions retain the original arithmetic order. Both
explicit and recognized scans use this kernel. Other supported shapes
keep the four-warp path.

## Nsight Systems

[Measurements](kernels.csv) are mean GPU microseconds per 128-token
prompt and per decode token. Each phase launches one scan per call.
Two warm sequences with 16 fixed decode inputs followed a cold sequence.
The four [traces](trace.csv) use NVTX phase markers and graph node tracing.
[Kernel details](detail.csv) and [family totals](families.csv) are separate
from uninstrumented throughput.

| Cache and execution | Scan prefill #270 → current | Scan decode #270 → current |
| --- | ---: | ---: |
| FP32 | 62.98 → 41.47 | 7.67 → 3.02 |
| BF16 | 62.63 → 41.49 | 7.65 → 3.14 |
| BF16 + PTX | 58.74 → 41.55 | 7.25 → 3.13 |
| BF16 + PTX + replay | 63.15 → 41.73 | 7.69 → 3.08 |

The scan saves about 17 µs per prompt and 4 µs per decode token with
BF16 and PTX. Those savings are a small fraction of end-to-end latency.
BF16 denotes a weight cache. The recurrence still uses Float32.

## Reproduction

Run on black from the repository root, using the same Wide fixture as
[#270](../qwen-grouped/README.md). The two-layer synthetic model does
not establish full-model performance.

```sh
cargo build --release --locked -p tensor-engine-llm --features cuda,qwen4 --example qwen4
bash benchmarks/stress/qwen-grouped/run.sh /path/to/wide
python3 -B benchmarks/stress/qwen-grouped/report.py --scan logs
```

Omit the logs argument to verify saved predictions and rebuild the tables.
To import the phase-marked Nsight SQLite exports from this directory,
run `python3 ../qwen-cuda/analyze.py DIRECTORY fp bf bfptx bfptxgraph`.

## End-to-end results

[All six modes](summary.csv) use black's RTX 4070 Ti SUPER and P-core 8.
The table uses the median of eight process medians, each excluding one
cold run and timing five warm sequences. BF16 cache, PTX on, replay off.
[llama.cpp](../qwen-replay/rates.csv) uses its archived pooled warm median.
All rates are tokens/s.

| Prompt | Phase | Saved #270 | Current | Change | Saved llama.cpp |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Prefill | 32,471 | 29,166 | −10.18% | 33,655 |
| 32 | Decode | 2,060 | 2,020 | −1.98% | 1,951 |
| 128 | Prefill | 89,950 | 86,393 | −3.95% | 95,270 |
| 128 | Decode | 1,979 | 1,965 | −0.68% | 1,976 |

All 9,792 predictions in the [sweep](wide.csv) matched the same #270
precision mode. The known BF16 difference at decode step 7 for 32 inputs
and the llama.cpp difference at step 5 for 128 inputs remain.

The scan alone does not explain the slower sweep. Other kernels in the
128-token BF16 + PTX trace took 990 → 1,044 µs combined. In particular,
the matrix family rose from 393 to 410 µs and interpreted expressions
from 221 to 236 µs. Those kernels were unchanged. The traces cannot
establish why their timings varied.

In [ten alternating rounds](pairs.csv) with the archived #270 binary,
the median within-round change was −0.92% for 32-token prefill and
+0.42% at 128. Decode changed +0.09% and −0.56%. Both builds showed
large shifts across processes. We retained every round and repeated
the comparison with 40 warm sequences per process.

The [extended comparison](extended.csv) showed +0.16% and +0.59% for
32- and 128-token prefill, and +0.94% and −0.29% for decode. These are
medians of ten within-round throughput ratios. Faster scan kernels did
not yield a clear end-to-end gain. The archived sweep slowdown also did
not reproduce at its original magnitude.

Run `bash pair.sh WIDE_DIRECTORY PATH_TO_270_BINARY` from the release
root using the script in this directory. Set `RUNS=41 DEST=extended`
for the longer control. Import the output with `python3 pairs.py pairs`
or `python3 pairs.py --extended extended` using the corresponding log
directory. Omitting the directory checks the tracked measurements.
