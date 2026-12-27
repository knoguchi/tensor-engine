# Roadmap

The [backend guide](backends.md) describes current support. These experiments
have no scheduled release.

## Measure device placement

The runtime already moves live tensors between host memory and one GPU.
The [CUDA budget sweep](../benchmarks/cuda-budget/README.md) measures
when those transfers cost more than the computation they enable. Extend
that baseline to additional graphs and backends.

- Run the same graph with a zero budget, a budget that forces eviction and
  a budget large enough to keep every intermediate on the GPU.
- Record peak bytes, transfer counts, time spent waiting and total latency.
  Vary the batch size independently of the weight matrix.
- Check shapes, output order, rounding error and non-finite values against
  CPU execution before comparing speed.

Use those measurements to decide when to retain shared inputs across calls.
A persistent cache needs an identity for immutable data, an eviction policy
and a rule for when the host can release the original buffer.

## Test model-specific optimizations

Use the [Granite comparison](../benchmarks/granite/README.md) to identify
expensive sequences of operations. Prototype fused kernels in
[tensor-engine-llm](../tensor-engine-llm/README.md). Keep the graph built
from generic operations as a reference for correctness. Report prompt
processing and single-token decoding separately.

For distributed attention, compare a partitioned key-value cache with a
single cache at the same precision. Test uneven and fully masked partitions.
Track bytes exchanged per token, peak memory and latency as context grows.
Define who releases partitions after cancellation or a retry.
