# Performance and memory

Choose a backend using your input shapes, batch size and memory budget.
Time the whole call, including transfers if your inputs start on the host.
Use [placement inspection](backends.md#check-placement-before-execution)
to check which steps can run on the GPU. The examples below use the
latest saved measurements for each workload. Each has a different timing
boundary and memory counter.

## Batched matrix products

For a [transposed product](backends.md#transposed-products-on-metal),
store the left Float32 input as 257 × 63 per row and the shared right
input as 129 × 257. Transposing both inside the graph produces a
63 × 129 output per row. On Apple M4 Pro with Metal fusion enabled,
one dispatch reads both inputs directly.

| Logical rows | Median latency | Peak live tensor bytes |
| ---: | ---: | ---: |
| 8 | 177.7 µs | 910,788 |
| 32 | 205.6 µs | 3,245,316 |

The 84 timed calls include planning and GPU completion. Inputs already
reside on Metal. Output readback is outside the timer. Peak live storage
here is exactly the two inputs and the output. Budget separately for
allocator overhead and driver resources.

## Repeated graph execution

In the [wind tunnel](../examples/lbm/README.md), a single graph loop
advances a 256 × 96 grid for 4,096 steps and collects all nine Float32
populations every 64 steps. The output history uses 54 MiB. Increasing
the sampling interval reduces history storage while keeping every update.

| Backend | Median time | Peak TE host bytes | Peak TE device bytes |
| --- | ---: | ---: | ---: |
| Apple M4 Pro CPU | 3,140.62 ms | 114,130,944 | 0 |
| Apple M4 Pro Metal | 875.41 ms | 113,246,208 | 4,521,984 |
| Intel Core i7-14700KF CPU | 4,171.78 ms | 114,130,944 | 0 |
| RTX 4070 Ti SUPER CUDA | 546.84 ms | 113,246,208 | 4,521,984 |

Times cover three runs after warm-up, including collection and excluding
the final read into caller memory. All 64 samples matched exactly across
the four backends. [TE working memory](../tensor-engine/docs/c-api.md#measure-memory)
excludes caller buffers, cached allocations and driver overhead. On Apple
silicon both columns describe uses of the same physical memory.

## Language model inference

For [Granite 3.1 1B A400M Instruct](../tensor-engine-llm/README.md#resident-granite-on-metal)
with Q8_0 weights on an Apple M4 Pro, use the prefill rate to estimate
prompt processing time and the decode rate for subsequent tokens.

| Prompt tokens | Prefill tokens/s | Decode tokens/s | Peak process footprint |
| ---: | ---: | ---: | ---: |
| 32 | 813.0 | 197.8 | 1,461 MiB |
| 128 | 2,161.6 | 194.9 | 1,477 MiB |
| 512 | 4,335.6 | 187.0 | 1,541 MiB |
| 1,024 | 5,464.0 | 175.9 | 1,628 MiB |
| 2,048 | 5,397.9 | 152.1 | 1,800 MiB |
| 4,096 | 3,100.2 | 121.1 | 2,144 MiB |

Each row reports medians across three fresh processes, each running
one prompt and 16 fixed decode inputs. The process footprint includes
model initialization. Do not add Metal buffer sizes to it.

For SQL workloads, measure [ClickHouse query latency and memory](clickhouse/performance.md)
with the same block size and execution settings as your application.
