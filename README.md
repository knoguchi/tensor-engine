# Tensor Engine

[![Build](https://github.com/knoguchi/tensor-engine/actions/workflows/build.yml/badge.svg?branch=develop)](https://github.com/knoguchi/tensor-engine/actions/workflows/build.yml)

> **ROCm support is experimental.** We have tested this backend only in
> PantheonSim. We have never tested it on a physical AMD GPU.

Tensor Engine evaluates dense tensors in batches. Multiply rows by a shared
matrix or describe a computation as a typed graph. The caller supplies input
and output buffers and schedules synchronous calls. A graph can use the CPU and
one GPU together. Both Rust and C support CUDA and ROCm on Linux and Metal on macOS.

It is designed for ClickHouse. A call takes a block of rows, constant weights
stay on the GPU for the next queries, and column blocks in the codecs `ALP` and
`T64` are decoded on CUDA or ROCm as they are stored in a table.

[Read the handbook](https://knoguchi.github.io/tensor-engine/) · [Browse the source guides](docs/SUMMARY.md)

[Compare CPU, Metal and CUDA](docs/validation.md) on the same matrix products, wind tunnel and weather graphs.

## Getting started

- [Build and test the workspace](docs/getting-started.md) with Rust 1.92 or later.
- [Multiply two rows](tensor-engine-cpu/README.md#example) or [run a classifier](tensor-engine-runtime/README.md#example) in Rust.
- [Link the C library](tensor-engine/README.md) or [call it from ClickHouse](docs/clickhouse-integration.md).
- [Choose a backend](docs/backends.md) for your data types and memory budget.

## Examples

- [Standalone Tensor Engine](examples/README.md) — watch a Kármán vortex street, compare three wing angles or simulate rainfall.
- [ClickHouse integration](examples/clickhouse.md) — step the same graphs from SQL and inspect intermediate results.

## Crates

| Crate | Purpose |
|-------|---------|
| [`tensor-engine-core`](tensor-engine-core/README.md) | Data types, descriptors, batches, and the `matmul` contract |
| [`tensor-engine-ir`](tensor-engine-ir/README.md) | Typed computation graph with shape resolution |
| [`tensor-engine-cpu`](tensor-engine-cpu/README.md) | CPU implementation of the operations, and decoders of column codecs |
| [`tensor-engine-cuda`](tensor-engine-cuda/README.md) | CUDA GPU backend for matrix products and graphs (Linux) |
| [`tensor-engine-rocm`](tensor-engine-rocm/README.md) | AMD GPU backend for products, graphs and column decoding (Linux) |
| [`tensor-engine-metal`](tensor-engine-metal/README.md) | Metal GPU backend for matrix products and graphs (macOS) |
| [`tensor-engine-runtime`](tensor-engine-runtime/README.md) | Graph execution |
| [`tensor-engine-llm`](tensor-engine-llm/README.md) | Optional language model operations and Granite inference |
| [`tensor-engine`](tensor-engine/README.md) | C ABI, built as the static library `libtensor_engine.a` |

The API is under development. See the [architecture](docs/architecture.md)
for crate boundaries and the [roadmap](docs/roadmap.md) for experiments.
The optional [Granite benchmark](benchmarks/granite/README.md) compares
inference with llama.cpp.

## License

[Apache License 2.0](LICENSE)
