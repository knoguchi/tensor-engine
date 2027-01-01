# Elementwise fusion across a reduction

The expression provider can keep a private Float32 sum in a register
and evaluate its consumer after the final accumulation. The producer
and consumer share one input table. CUDA applies the consumer only in
the final kernel when a reduction needs multiple blocks. Metal retains
compensated accumulation for bare sums and leaves large sums that
require a separate tree to the original implementation.

Set `TE_DISABLE_REDUCTION_FUSION=1` before constructing the provider for
the comparison path. Other fusions remain enabled. The
[GPU tests](../../../tensor-engine/tests/reduction_fusion.rs) compare
both paths with the CPU across widths 7–4,097, middle-axis reductions,
gating, repeated reads, visible outputs, cancellation and non-finite
inputs. The runtime also checks branching and expanding broadcasts.

## Intermediate storage

The GPU tests above check the selected operation and actual fused
dispatch count. For the three cases below, the original graph writes a
Float32 sum and the fused consumer uses it directly. These byte counts
come from the resolved sum shapes. They exclude allocator rounding and
partial sums inside a split kernel. The measured pool peaks below track
physical allocations separately.

| Test | Sum elements across rows | Logical intermediate bytes off → on |
| --- | ---: | ---: |
| Inverse RMS | 3 × 5 | 60 → 0 |
| Gated middle-axis sum | 4 × 2 × 3 | 96 → 0 |
| Scaled field diagnostic | 1 × 5 | 20 → 0 |

When the gated sum is also a graph output, both modes preserve its
96 bytes and the test checks that the provider skips this fusion.

## Standard stress results

Times are warm medians in milliseconds. The table uses the longer
case for each workload, including the isolated Metal repeat for Qwen4.
Black ran on P-core 8. The linked reports include shorter cases, raw
trials, measurement boundaries and reproduction commands.

| Workload | M4 Pro Metal | RTX 4070 Ti SUPER CUDA | Dispatch change per backend | Peak TE memory change |
| --- | ---: | ---: | ---: | ---: |
| [Qwen4 Wide](models/README.md), 128 + 16 | 28.005 → 26.778 | 14.846 → 14.898 | −702 per six sequences | −8 KiB in graph pool |
| [Granite](models/README.md#granite-control), 4,096 + 128 | 2,421.169 | 347.036 | Fixed dedicated path | Same control |
| [Wind](physics/README.md), 4,096 steps | 857.772 → 795.797 | 544.392 → 543.520 | 94,208 per trajectory in both modes | 4,521,984 bytes in both |
| [Weather](physics/README.md), 2,400 steps | 3,980.957 → 3,947.410 | 5,378.931 → 5,362.490 | 588,000 per trajectory in both modes | 491,520 bytes in both |

Only Qwen4 exercised the new path. All model predictions matched their
respective TE references. The field comparisons matched exactly on
21,479,424 sampled values per backend. The field graphs form sums with
binary additions or host diagnostics, so their timing differences cannot
be attributed to the new kernel. Granite uses one control measurement
per case, including saved CUDA timing and peak data from #233.

For Qwen4 the shorter 32-token case also removed 702 launches and
8 KiB. CUDA showed no timing improvement at either length.
[Nsight Systems](models/kernels.csv) shows that fewer kernels ran
inside CUDA Graphs and more ran outside. The launch counts alone
cannot isolate the cost of that change. Metal counts TE dispatches
and reports the unchanged MPS calls separately.
