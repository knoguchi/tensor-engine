# Roadmap

The current engine runs on one CPU thread per call and operates on dense host
memory. The following experiments have no scheduled release. The
[architecture](architecture.md) describes what works today.

## GPU execution

[`tensor-engine-cuda`](../tensor-engine-cuda/README.md) runs matrix products
on an NVIDIA GPU on Linux, with shared inputs kept on the device in a
least-recently-used cache with a byte limit. Graphs run the same products on the
device when the right operand is a loaded shared input. Each call still copies inputs
and results. The C ABI version is 2 (0.3.0) and selects the device with
`te_gpu_set_device`.

[`tensor-engine-metal`](../tensor-engine-metal/README.md) runs a direct
`Float32` matrix product on the default Metal device, with shared inputs kept on
the device. The direct matrix API copies inputs and results on each call.

The Rust runtime can also place consecutive Float32 operations on one CUDA
or Metal device through [execute_on](../tensor-engine-runtime/README.md#device-placement).
Graph buffers last for one call. The C ABI still uses the existing matrix
accelerator. Next, measure the cost of synchronization and retaining shared
inputs across calls.

- Compare a single matrix multiplication, a batch of rows and one token of
  autoregressive decoding. Report transfer and synchronization time separately.
- Compare results against the CPU backend, including shapes, output order,
  quantization error and non-finite values.
- Decide how an adapter will describe device memory and signal completion
  before it reuses a buffer. A host pointer currently denotes CPU-accessible memory.

## Distributed attention

Split the key and value matrices across machines and measure how much work
each machine can do locally for one new token. Weights remain fixed while the KV
cache grows, so vary context length independently of model size.

- Compare the distributed result with attention over the full cache. Check
  normalization across partitions, including uneven and fully masked partitions.
- Record bytes exchanged per token, peak memory per machine and end-to-end
  latency. Compare with one machine at the same precision.
- Decide which component owns each partition and what happens when a query
  is cancelled or retried.

These experiments will inform the backend and memory interfaces. Applications
can keep using the current synchronous CPU API while those questions are open.
