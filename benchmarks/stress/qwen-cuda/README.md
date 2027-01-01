# Qwen4 Wide on CUDA after resident buffer reuse

The [#228 measurements](#compact-scan-and-cached-bf16-products) at 128
tokens put llama.cpp at 1.39× TE prefill and 1.34× TE decode with
the optional BF16 cache. The 7.58× and 3.09× gaps below describe the
earlier buffer pool baseline. This two-layer synthetic fixture cannot
establish full model speed.

## End-to-end measurements

Black, RTX 4070 Ti SUPER, P-core CPU 8, release build, TE 512 MiB,
llama.cpp d3178706c, cuda-native, Flash Attention off, F32 KV.
The Wide fixture uses 1,024 hidden units and eight experts with two
selected per token. Both paths use the same token IDs and fixed 16
continuation inputs. Rates are tokens per second from median durations,
excluding the first of six runs per process. The [timings](timings.csv)
include all runs and predictions. 10 warm samples at 32 and 40 at 128.

| Prompt | Run | Prefill | Decode |
| ---: | --- | ---: | ---: |
| 32 | Saved TE 7b8d2a1 | 7,256 | 515 |
| 32 | Saved llama.cpp | 32,065 | 1,945 |
| 32 | TE with pool | 8,909 | 680 |
| 128 | Saved TE 7b8d2a1 | 10,858 | 492 |
| 128 | Saved llama.cpp | 94,854 | 1,969 |
| 128 | TE with pool | 13,046 | 641 |
| 128 | Paired TE with pool | 12,919 | 639 |
| 128 | Paired TE one prefix | 26,898 | 637 |
| 128 | Paired llama.cpp | 97,909 | 1,977 |
| 128 | Paired llama.cpp without graph replay | 99,719 | 1,722 |

The first two saved series reproduce the reported 8.74× and 4.00× gaps
at 128. The pool build f607963 has the same tree as develop 4a75e5f.
Comparisons to saved timings include host variability. The last four
rows alternate execution order across eight rounds. With the pool
build the paired gaps are 7.58× and 3.09×. One-prefix execution narrows
the prefill gap to 3.64×. All TE greedy predictions matched each other,
including both controls and all traces. llama.cpp agreed at 32. At 128
the existing fifth decode discrepancy remains (TE 6043, llama.cpp 1420).
The predictions are never fed back. Matching IDs do not prove equal logits.

## Where GPU time goes

Nsight Systems 2025.5.2, CUDA and NVTX, graph nodes traced. Mean summed
kernel durations in microseconds for the original 128-token comparison.
Prefill covers all 128 tokens. Decode is per token. Two warm traces per
variant after one cold run. Each kernel appears in one family. Fusions
can move work between families. For example a fused HC operation includes
work that TE expresses as reductions and maps. These are differences in
device work, not additive explanations of unprofiled wall time.

| Kernel family | TE prefill | llama.cpp | TE decode | llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| Matrix products and helpers | 3398 | 433 | 353 | 269 |
| Pointwise | 1570 | 101 | 336 | 56 |
| Layout, copies inside kernels and strided maps | 1085 | 84 | 123 | 16 |
| Reduction and normalization | 253 | 46 | 51 | 25 |
| Indexing and routing | 174 | 33 | 66 | 30 |
| DeltaNet scan | 93 | 45 | 8 | 1.5 |
| Dedicated HC, convolution and RoPE | folded into rows above | 40 | folded into rows above | 15 |
| Total | 6573 | 782 | 936 | 413 |

Matrix products account for about 51% of the summed prefill difference.
Pointwise and layout together account for 43% of that difference and
74% of the decode difference. The scan accounts for less than 2% in
either phase. The [family breakdown](families.csv) includes the 32-token
and experimental runs. [Operators](operators.csv) report TE IR operations
and llama.cpp kernel names. [TE scopes](scopes.csv) are a separate view
of the same work. Generic llama.cpp GEMMs cannot be uniquely assigned to
layers by their names.

* TE's largest prefill scopes are hyper-connections (1,948 µs), MoE
  (1,813), linear attention including Scan (968), indexed attention
  (868) and lexical processing (781). Decode costs 227, 144, 133, 169
  and 133 µs per token respectively. The terminal attention layer skips
  most prefix queries. This case is not dense full-prompt attention.
* TE dispatches 201 matrix kernels versus 55, including helpers. The
  current TE path uses 132 Ampere SGEMMs. llama.cpp uses 23 CUTLASS
  tensor-op Kernel2 launches plus other products including mul_mat_f_ids.
  The checkpoint has combined HC down/inject, QKV/gate and beta/alpha
  projections. Matrix shapes, packing and arithmetic paths differ.
* The [resident execution path](../../../tensor-engine-runtime/src/device/pipeline.rs)
  installs the plan cache and automatically recognizes scans. It does not
  install the backend Expressions provider. No expression_map, fused RMS
  or transpose-product replacement appeared in these TE traces. At 128
  the original graph still launches 733 multiply, 425 add, 183 transpose
  and 216 concat kernels in prefill. The strided map kernel also handles
  broadcast arithmetic. Its entire duration cannot be called copy time.
* [MoE routing](../../../tensor-engine-llm/src/qwen4/resident/prefill.rs)
  downloads IDs, groups on the CPU and reuploads order information.
  For the 127 prefix positions, two UInt32 routes per token require
  1,016 bytes. The issue is the dependency boundary. The small transfer
  volume itself cannot explain the latency.

## Controls and runtime costs

[Trace summaries](summary.csv) aggregate decode over 16 steps. The NVTX
scopes include instrumentation. TE prefill traced at 13–34 ms with the
pool, compared with 9.81 ms without tracing. API calls, GPU busy spans
and waits overlap. Never infer host time by subtracting traced kernel
time from a separate untraced run.

1. **Pool.** The original and current builds launch the same 2,431
   prefill and 7,980 decode kernels. Async allocation requests fell
   from 3,000 to 11 then zero on successive warm prefills. Across
   16 decode steps they fell from 10,156 to zero. CUDA API calls fell
   from 84,832 to 23,896 in decode. This is why a kernel-only profile
   misses a major change. Per-token device time stayed near 0.93 ms.
2. **Prefix batching.** Only in a disposable build, replace 32/32/32/31
   by a single 127-token prefix before the final token. Median prefill
   fell from 9.908 to 4.759 ms. Kernels fell from 2,431 to 1,108,
   matrix kernels from 201 to 84, matrix time from 3,428 to 1,192 µs,
   and uploads from 673 to 288 (7.17 to 1.92 MB). Scan launches fell
   from five to two. The experiment changes graph sizes, packing and
   completion boundaries together. Decode was effectively unchanged.
3. **Replay.** llama.cpp replays 15 graphs covering 2,385 of 2,544
   decode launches. Disabling replay leaves the kernel count unchanged
   and raises median latency from 506 to 581 µs/token. Prefill has no
   replay in either trace. This control measures llama.cpp only.
4. **Small transfers.** TE makes 2,456 H2D copies per 16 decode steps,
   including 2,192 four-byte copies. llama.cpp makes 240, including 32
   four-byte copies. TE has 2,440 event and 128 stream synchronizations
   on the host across those steps. Synchronization calls can complete
   immediately. TE downloads only 128 bytes versus 524,288 bytes for
   llama.cpp. Logit download volume is not TE's main disadvantage.

## General runtime experiments in priority order

1. Batch independent rows up to a live-memory limit. Keep ordered state
   and observation boundaries explicit. Validate chunk boundaries, longer
   prompts, low budgets and streamed weights before changing any default.
2. Expose expression fusion to resident planning before allocation. Cache
   replacements with shapes and alias constraints. Count actual launches,
   inline scalar constants and propagate strided views. Check HC, RMS and
   gated reductions along with stencil and weather graphs.
3. Group device-resident IDs and restore row order without a CPU barrier.
   Combine projections that share inputs and represent their outputs as
   views. Test repeated and empty groups and compare against Granite.
4. Replay stable graph regions after binding scratch and dynamic inputs.
   Track captures, replays and invalidations separately. Check growing KV,
   route changes, views, cancellation and pressure. Test partial cache
   writes instead of repeated full concatenations in decode.

## Reproduction

On black, run `bash benchmarks/stress/qwen-cuda/reproduce.sh WIDE SAVED`
from a full repository clone with the two revisions, CUDA, Nsight Systems,
the local llama.cpp build under ~/p/llama.cpp/build-cuda13 and cached Cargo
dependencies. WIDE must match [the hashes](inputs.sha256). SAVED holds
the original new- and llama-*.out files. The script prints a fresh
directory and instruments disposable source copies. Run
`python3 analyze.py .` there to regenerate the tables, including detailed
operations.csv. The original archive on black is
`~/profiles/tensor-engine/4a75e5f-qwen-wide`. Trace names prev128, te128,
single128, llama128 and eager128 identify the saved revision, pooled TE,
one-prefix TE, native llama.cpp and llama.cpp without replay.

## Resident batching and fusion

[Measured rates](resident.csv) use the same black fixture, P-core and
continuation as above. Each condition alternates binary order for four
rounds with one cold and five warm runs per process. The median covers
20 warm durations. All 408 prediction IDs per variant and condition
matched the baseline, including the cold runs. This checks greedy IDs
on a fixed continuation only. The llama.cpp discrepancy above remains.

| Prompt | MiB | Base pp / tg | Batch only | Batch and fusion |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 512 | 8956 / 679 | 8921 / 675 | 13361 / 1230 |
| 33 | 512 | 9439 / 688 | 9446 / 685 | 14002 / 1230 |
| 34 | 512 | 7363 / 691 | 9626 / 677 | 14211 / 1230 |
| 128 | 384 | 12944 / 634 | 27507 / 640 | 36153 / 1175 |
| 128 | 512 | 13003 / 642 | 27349 / 638 | 36150 / 1176 |
| 512 | 400 | 15630 / 633 | 43758 / 616 | 42877 / 1160 |
| 512 | 512 | 15655 / 639 | 56738 / 626 | 64541 / 1164 |
| 1024 | 512 | 16173 / 631 | 54166 / 602 | 47013 / 1150 |

The last token stays separate. RowBatch limits each eligible prefix by
the estimated live storage of every stage and replans after each chunk.
The model supplies the stage sizes. A lower budget splits the 511-row
prefix into two chunks at 400 MiB, versus one at 512 MiB. The fused path
has lower prefill throughput than batching alone by 2.0% at 512/400
and 13.2% at 1024/512. Both use two chunks. Investigate rebuilding
programs for alternating shapes before changing fusion policy.

[CUDA traces](resident-trace.csv) show 370 prefill launches and 2860
launches over 16 decode steps at 128/512. The saved te128 trace had
2431 and 7980. Four-byte uploads fell from 560 to 6 and 2192 to 80.
[Kernel families](resident-families.csv) include expression kernels
and two prefill scan launches. The resident provider keeps the latest
shape per graph slot. The cached plan is valid only inside the interval
preserving the accepted and rejected fusion candidates.

To reproduce, build the qwen4 example in release mode with cuda,qwen4
and copy it to base (4a75e5f), batch (current code without the
`.with_fusion()` call in Qwen4 Engine::new), and both (current code).
Use the disposable directory and Wide inputs above. Run
`bash benchmarks/stress/qwen-cuda/resident.sh` and
`python3 benchmarks/stress/qwen-cuda/resident.py results`.
For the instrumented build, follow build.sh and capture.sh with trace
name resident128 and run analyze.py on the resulting directory.
Raw samples and Nsight Systems files are under
`~/profiles/tensor-engine/4a75e5f-resident-batch` on black.

## Compact scan and cached BF16 products

The [raw trials](fast.csv) use the same two-layer Wide model, P-core 8,
512 MiB total and fixed continuation as above. Both current modes ran in
alternating order. Rates are tokens/s from median durations after dropping
one cold run per process. There are 40 warm runs at 128 and 10 elsewhere.
The reference is the saved paired llama.cpp run at 128 and saved standard
run at 32. No llama.cpp measurements are available here for longer inputs.

| Prompt | Default F32 pp / tg | BF16 cache pp / tg | llama.cpp pp / tg | llama.cpp / cached pp / tg |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 18835 / 1430 | 23607 / 1618 | 32065 / 1945 | 1.36× / 1.20× |
| 33 | 19622 / 1429 | 23067 / 1622 | — | — |
| 34 | 19898 / 1430 | 24207 / 1621 | — | — |
| 128 | 57460 / 1321 | 70328 / 1478 | 97909 / 1977 | 1.39× / 1.34× |
| 512 | 126158 / 1302 | 131762 / 1474 | — | — |
| 1024 | 125652 / 1292 | 131595 / 1458 | — | — |

The 1.5× goal at 32 and 128 requires the opt-in cache here. Each mode
matched all 1,836 saved TE prediction IDs, including cold runs. This does
not establish logit equality or resolve the previous discrepancy with
llama.cpp. BF16 GEMM rounds both operands and accumulates in F32. The
packed GEMV reads F32 activations. The example reserves 96 MiB inside the
budget (84 MiB for weight copies and 12 MiB for scratch). Original F32
weights remain available for fallback.

The final token shares upstream work with the prefix. The terminal layer
separates it for the query. Each eligible recurrence uses a standalone
two-output pipeline scan, avoiding an unrolled graph and reserving two
states independent of prompt length. Full index groups reduce together.
The device reads selected matrix rows directly and the host sends only
the needed embedding values during decode.

[Traces](fast-trace.csv) show 283 prefill launches and 2,652 over 16
decode steps at 128, down from 370 and 2,860. Decode uploads went from
2,109,856 to 143,456 bytes. [GPU kernel times](fast-families.csv) show
prefill products including packing at 659 µs and expressions at 507 µs.
The preceding revision took 1,213 and 1,222 µs respectively.

Run fast.sh from a disposable checkout with the CUDA release example at
./opt and the same Wide fixture at ./wide. Run fast.py fast REFERENCE
where REFERENCE contains the previous N-512-1-both.out files. The archive
on black at ~/profiles/tensor-engine/qwen-wide-compact-scan includes
the reference files, all new runs, both scripts and the instrumented
resident128 trace. Use analyze.py on that directory to regenerate the
trace tables. The capture uses TE_QWEN4_BF16_MIB=96.
