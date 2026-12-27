# Tensor Engine

[![Build](https://github.com/knoguchi/tensor-engine/actions/workflows/build.yml/badge.svg?branch=develop)](https://github.com/knoguchi/tensor-engine/actions/workflows/build.yml)

Tensor Engine runs tensor computations over batches of database rows. The host
owns the columns, schedules the work and supplies the output buffers. Each call
runs synchronously on one CPU thread. Use Rust directly or link the C library.

- **Multiply a column by a shared matrix** with [`matmul`](#rust).
- **Run a model** with the [graph language](tensor-engine-ir/docs/graph-language.md)
  and [runtime](tensor-engine-runtime/README.md#example).
- **Embed in C or C++** with the [C API](tensor-engine/docs/c-api.md).
- **Try SQL** in the separate [ClickHouse integration](docs/clickhouse-integration.md).

The API is under development. Rust callers can [run Float32 graphs](tensor-engine-runtime/README.md#device-placement)
on CUDA or Metal with CPU fallback. See the [roadmap](docs/roadmap.md). For a complete inference example,
see Granite in [Rust](tensor-engine-llm/examples/granite/main.rs)
or [C](tensor-engine-llm/examples/granite.c). The [Granite CPU benchmark](benchmarks/granite/README.md)
compares the same graph workload with llama.cpp.

## Crates

| Crate | Purpose |
|-------|---------|
| [`tensor-engine-core`](tensor-engine-core/README.md) | Data types, descriptors, batches, and the `matmul` contract |
| [`tensor-engine-ir`](tensor-engine-ir/README.md) | Typed computation graph with shape resolution |
| [`tensor-engine-cpu`](tensor-engine-cpu/README.md) | CPU implementation of the operations |
| [`tensor-engine-cuda`](tensor-engine-cuda/README.md) | CUDA GPU backend for matrix products and graphs (Linux) |
| [`tensor-engine-metal`](tensor-engine-metal/README.md) | Metal GPU backend for matrix products and graphs (macOS) |
| [`tensor-engine-runtime`](tensor-engine-runtime/README.md) | Graph execution |
| [`tensor-engine-llm`](tensor-engine-llm/README.md) | Optional language model operations and Granite inference |
| [`tensor-engine`](tensor-engine/README.md) | C ABI, built as the static library `libtensor_engine.a` |

## Compatibility

`matmul` computes a direct product of a `Float32` or `Float64` row and a matrix. The operand types decide which
backends can run it.

| Left operand | Right operand | Result | [CPU](tensor-engine-cpu/README.md) | [CUDA](tensor-engine-cuda/README.md) (Linux, NVIDIA) | [Metal](tensor-engine-metal/README.md) (macOS) |
|---|---|---|:---:|:---:|:---:|
| `Float32` | `Float32` | `Float32` | yes | yes | yes |
| `Float32` | `Int8` | `Float32` | yes | yes | yes |
| `Float32` | `Q8_0` | `Float32` | yes | yes | yes |
| `Float64` | `Float64` | `Float64` | yes | yes | no |
| `Int8` | `Int8` | | no | no | no |

| Backend | Operating systems | Hardware | Tested on |
|---|---|---|---|
| CPU | Linux, macOS | x86-64 (AVX2, AVX-512, AVX-VNNI) and ARM64 (NEON), others portable | Linux x86-64 and ARM64 in CI, macOS locally |
| CUDA | Linux | NVIDIA GPU with a driver that provides `libcuda`; building needs nvcc | Linux x86-64, GeForce RTX 4070 Ti SUPER |
| Metal | macOS | GPU with Metal support | Apple M4 Pro |

Apple GPUs have no double precision, so `Float64` is not available on Metal.
- **Graphs.** Graphs run on the CPU. A matrix product in a graph whose right operand is a loaded shared input also runs on a
  GPU backend when one is selected. The shared inputs stay on the device between calls. Other operations stay on the CPU.

## Build

Requires Rust 1.92 or later.

```bash
cargo build --workspace --release --locked
cargo test --workspace --locked
```

Run `bash tensor-engine/tests/c/run.sh` with a C and C++ toolchain that supports
AddressSanitizer and UndefinedBehaviorSanitizer. It tests the ABI and runs the C examples.

## Usage

### Rust

Two rows of features multiplied by one shared weight matrix:

```rust
use tensor_engine_cpu::matmul;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};

fn main() -> Result<(), TensorError> {
    let features = [1.0f32, 2.0, 3.0, 4.0];
    let weights = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
    let mut prediction = [0.0f32; 6];

    matmul(
        &TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [2]),
            data: BufferView::from_slice(&features),
            rows: 2,
            is_constant: false,
        },
        &TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [2, 3]),
            data: BufferView::from_slice(&weights),
            rows: 2,
            is_constant: true,
        },
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [3]),
            data: MutableBufferView::from_slice(&mut prediction),
            rows: 2,
        },
    )?;

    assert_eq!(prediction, [1.0, 2.0, 3.0, 3.0, 4.0, 7.0]);
    Ok(())
}
```

### C

Call `te_matmul_resolve` to get the output type and size, allocate the output,
then call `te_matmul`. `te_model_load` and the functions after it do the same for
a whole graph. See
[`tensor_engine.h`](tensor-engine/include/tensor_engine.h).

## Documentation

Start with the [architecture](docs/architecture.md) for a walkthrough of one
batch. Each crate includes its guide in the source package and in Rustdoc.
Run `cargo doc --workspace --no-deps --open` to browse the local API.

| Guide | Use it to |
| --- | --- |
| [Tensor semantics](tensor-engine-core/docs/tensor-semantics.md) | Choose shapes, allocate buffers and interpret error codes |
| [Graph language](tensor-engine-ir/docs/graph-language.md) | Write S-expressions and check operator constraints |
| [CPU execution](tensor-engine-cpu/docs/cpu-execution.md) | Understand quantization and CPU dispatch |
| [Memory management](tensor-engine-runtime/docs/memory-management.md) | Bind inputs and reuse intermediate storage |
| [C API](tensor-engine/docs/c-api.md) | Link the static library and manage a model handle |
| [ClickHouse integration](docs/clickhouse-integration.md) | Run the classifier from SQL |
| [Roadmap](docs/roadmap.md) | Explore GPU and distributed attention experiments |

## License

[Apache License 2.0](LICENSE)
