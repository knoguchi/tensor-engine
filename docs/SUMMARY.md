# Tensor Engine handbook

[Introduction](../README.md)

# Guide

- [Getting started](getting-started.md)
- [Architecture](architecture.md)
- [Choosing a backend](backends.md)
- [Cross-platform validation](validation.md)
  - [Weather stability traces](../benchmarks/performance/cross-platform/weather-instability/README.md)

# Embedding

- [Rust classifier](../tensor-engine-runtime/README.md)
- [C and C++ classifier](../tensor-engine/README.md)
- [ClickHouse integration](clickhouse-integration.md)
  - [Follow a query](clickhouse/architecture.md)
  - [Store tensors in columns](clickhouse/storage.md)
  - [Compute scores with array functions](clickhouse/sql.md)
  - [Run explicit graphs](clickhouse/graphs.md)
  - [Run on a GPU](clickhouse/gpu.md)
  - [Apply a graph to real data](clickhouse/applications.md)
  - [Performance and limits](clickhouse/performance.md)

# Reference

- [Tensor semantics](../tensor-engine-core/docs/tensor-semantics.md)
- [Graph language](../tensor-engine-ir/docs/graph-language.md)
- [Memory management](../tensor-engine-runtime/docs/memory-management.md)
- [CPU execution](../tensor-engine-cpu/docs/cpu-execution.md)
- [C API](../tensor-engine/docs/c-api.md)

# Rust crates

- [Core types](../tensor-engine-core/README.md)
- [Graph IR](../tensor-engine-ir/README.md)
- [CPU](../tensor-engine-cpu/README.md)
- [CUDA](../tensor-engine-cuda/README.md)
- [ROCm](../tensor-engine-rocm/README.md)
- [Metal](../tensor-engine-metal/README.md)

# Examples

- [Standalone Tensor Engine](../examples/README.md)
  - [Wind tunnel](../examples/lbm/README.md)
  - [Moist convection and rainfall](../examples/weather/README.md)
- [ClickHouse integration examples](../examples/clickhouse.md)
  - [Wind tunnel in SQL](../examples/lbm/clickhouse.md)
  - [Rainfall nowcast in SQL](../examples/mrms/README.md)

# Performance

- [Evaluation plan](../benchmarks/performance/README.md)
- [Granite inference in ClickHouse](../benchmarks/performance/clickhouse_llm/README.md)
- [CUDA memory budget](../benchmarks/cuda-budget/README.md)
- [Runtime optimization](../benchmarks/scaling/README.md)

# Language models

- [Language model operations and inference](../tensor-engine-llm/README.md)
- [Stream Qwen4 experts from disk](../tensor-engine-llm/examples/qwen4/README.md)
- [Benchmark against llama.cpp](../benchmarks/granite/README.md)
  - [Granite on Apple M4 Pro](../benchmarks/granite/metal-189.md)
  - [Metal operation profiles](../benchmarks/granite/metal-profile/README.md)
- [Metal and CUDA expert split](../benchmarks/granite/history/hybrid/README.md)

# Development

- [Roadmap](roadmap.md)
- [Writing documentation](writing.md)
