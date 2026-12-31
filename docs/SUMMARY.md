# Tensor Engine handbook

[Introduction](../README.md)

# Guide

- [Getting started](getting-started.md)
- [Architecture](architecture.md)
- [Choosing a backend](backends.md)

# Embedding

- [Rust classifier](../tensor-engine-runtime/README.md)
- [C and C++ classifier](../tensor-engine/README.md)
- [ClickHouse integration](clickhouse-integration.md)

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
- [Metal](../tensor-engine-metal/README.md)

# Applications

- [Rainfall nowcast in ClickHouse](../examples/mrms/README.md)
- [A warm bubble in Tensor Engine](../examples/weather/README.md)

# Performance

- [Evaluation plan](../benchmarks/performance/README.md)
- [Granite inference in ClickHouse](../benchmarks/performance/clickhouse_llm/README.md)
- [CUDA memory budget](../benchmarks/cuda-budget/README.md)
- [Runtime optimization](../benchmarks/scaling/README.md)

# Language models

- [Granite inference](../tensor-engine-llm/README.md)
- [Benchmark against llama.cpp](../benchmarks/granite/README.md)
- [Metal and CUDA expert split](../benchmarks/granite/history/hybrid/README.md)

# Development

- [Roadmap](roadmap.md)
- [Writing documentation](writing.md)
