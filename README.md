# Tensor Engine

[![Build](https://github.com/knoguchi/tensor-engine/actions/workflows/build.yml/badge.svg?branch=develop)](https://github.com/knoguchi/tensor-engine/actions/workflows/build.yml)

> **ROCm support is experimental.** We have tested this backend only in
> PantheonSim. We have never tested it on a physical AMD GPU.

Tensor Engine is a standalone, general-purpose library for dense tensor
computation. Use it from Rust, C or C++ to multiply a batch of vectors by
a shared matrix or run a typed computation graph. A graph can run on the
CPU alone or split work between the CPU and one GPU. GPU backends include
CUDA and ROCm on Linux and Metal on macOS.

Your application allocates the input and output buffers and decides when
to run each batch. This lets you reuse existing storage across calls.
You can also keep shared weights on the GPU between calls.

[Read the handbook](https://knoguchi.github.io/tensor-engine/) · [Browse the source guides](docs/SUMMARY.md)

[Compare CPU, Metal and CUDA](docs/validation.md) on the same matrix products, wind tunnel and weather graphs.

## Getting started

- [Build and test the workspace](docs/getting-started.md) with Rust 1.92 or later.
- [Multiply two rows](tensor-engine-cpu/README.md#example) or [run a classifier](tensor-engine-runtime/README.md#example) in Rust.
- [Link the library from C or C++](tensor-engine/README.md).
- [Choose a backend](docs/backends.md) for your data types and memory budget.

## Examples

[Run the standalone examples](examples/README.md) to watch a Kármán vortex
street, compare three wing angles or simulate rainfall.

For language models, [stream Qwen4 experts from disk](tensor-engine-llm/examples/qwen4/README.md)
or [run a complete Granite graph in Rust](tensor-engine-llm/README.md#run-granite).

## ClickHouse integration

[ClickHouse](docs/clickhouse-integration.md) is Tensor Engine’s primary
integration target. Its column-based execution model helped shape the
batch API. Because callers own the buffers, ClickHouse can pass its columns
directly to Tensor Engine. The library also supports decoding a subset of
ClickHouse’s native column codecs, including `ALP` and `T64`.

The [SQL examples](examples/clickhouse.md) run the same
graphs as the standalone examples.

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
| [`tensor-engine-llm`](tensor-engine-llm/README.md) | Reusable language model operations and inference examples |
| [`tensor-engine`](tensor-engine/README.md) | C ABI, built as the static library `libtensor_engine.a` |

The API is under development. See the [architecture](docs/architecture.md)
for crate boundaries and the [roadmap](docs/roadmap.md) for experiments.
See the [inference benchmarks](benchmarks/granite/README.md) for a comparison with llama.cpp.

## License

[Apache License 2.0](LICENSE)
