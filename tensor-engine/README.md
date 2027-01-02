# tensor-engine

[![crates.io](https://img.shields.io/crates/v/tensor-engine.svg)](https://crates.io/crates/tensor-engine)
[![docs.rs](https://docs.rs/tensor-engine/badge.svg)](https://docs.rs/tensor-engine)

Link `libtensor_engine.a` from C or C++ to multiply matrices or run a graph
over a batch of rows. The caller owns the buffers. A loaded model borrows
immutable shared inputs until release. Each call runs synchronously and returns any
updated state, such as a KV cache, in its outputs.

Read the [C API guide](docs/c-api.md) or open the [crate documentation](https://docs.rs/tensor-engine/).

## Build

```bash
git clone --branch develop https://github.com/knoguchi/tensor-engine
cd tensor-engine
cargo build --release -p tensor-engine
```

For GPU builds see [Select a GPU](docs/c-api.md#select-a-gpu) for feature and linker flags.

This makes the static library `target/release/libtensor_engine.a`. The header is
[`tensor-engine/include/tensor_engine.h`](https://github.com/knoguchi/tensor-engine/blob/develop/tensor-engine/include/tensor_engine.h).

To expose the C functions through an existing Rust library, add the dependency and re-export the API.

```toml
[dependencies]
tensor-engine = "0.7"
```

```rust
pub use tensor_engine::*;
```

## Example

Save the following C99 program as `classifier.c` in the workspace root. It computes
two class probabilities for each row of three features.

```c
#include <stdio.h>
#include <string.h>
#include "tensor_engine.h"

static const char *graph =
    "(graph"
    "  (shared weights Float32 (3 2))"
    "  (shared bias Float32 (2))"
    "  (per_row features Float32)"
    "  (output (softmax (add (matmul features weights) bias))))";

int main(void) {
    if (te_abi_version() != TE_ABI_VERSION) return 1;
    const float weights[] = {1, 0, 0, 1, 1, 1};
    const float bias[] = {2, 0};
    const float features[] = {1, 2, 3, 0, 3, 0}; /* two rows */
    const uint64_t weights_shape[] = {3, 2}, bias_shape[] = {2}, features_shape[] = {3};
    te_error error;

    const te_shared shared[] = {
        {{TE_FLOAT32, TE_PLAIN, 2, weights_shape}, weights, sizeof weights},
        {{TE_FLOAT32, TE_PLAIN, 1, bias_shape}, bias, sizeof bias},
    };
    te_model *model;
    if (te_model_load(graph, strlen(graph), shared, 2, &model, &error) != TE_OK) {
        fprintf(stderr, "%s\n", error.message);
        return 1;
    }

    /* The type and size of the result, known before there is any data. */
    const te_descriptor input_type = {TE_FLOAT32, TE_PLAIN, 1, features_shape};
    te_model_result type;
    int32_t code = te_model_resolve(model, &input_type, 1, 2, &type, 1, &error);

    float result[4];
    if (code == TE_OK && (type.dtype != TE_FLOAT32 || type.byte_len != sizeof result)) {
        fprintf(stderr, "Unexpected classifier output layout\n");
        te_model_release(model);
        return 1;
    }
    if (code == TE_OK) {
        const te_batch input = {input_type, features, sizeof features, 2, 0, NULL};
        const te_batch_output output = {{type.dtype, type.encoding, type.rank, type.shape}, result, sizeof result, 2};
        code = te_model_execute(model, &input, 1, &output, 1, &error);
    }
    te_model_release(model);
    if (code != TE_OK) {
        fprintf(stderr, "%s\n", error.message);
        return 1;
    }

    printf("%.2f %.2f\n%.2f %.2f\n", result[0], result[1], result[2], result[3]);
    return 0;
}
```

```bash
cc -I tensor-engine/include classifier.c target/release/libtensor_engine.a -lpthread -ldl -lm -o classifier
./classifier
```

```text
0.73 0.27
0.27 0.73
```

## Functions

| Function | Purpose |
|---|---|
| `te_abi_version` | returns the version of the ABI, to compare with `TE_ABI_VERSION` |
| `te_matmul_resolve` | returns the type and size of a product |
| `te_matmul` | writes a matrix product to the output buffer |
| `te_model_load` | prepares a graph, with shared inputs that stay in the caller's memory |
| `te_model_input_count`, `te_model_output_count` | return the number of inputs and outputs |
| `te_model_input_dtype`, `te_model_output_dtype` | return their element types |
| `te_model_input_encoding`, `te_model_output_encoding` | return how their elements are stored |
| `te_model_resolve` | returns the types and sizes of the outputs |
| `te_model_output_shapes` | returns the ranks and the known dimensions of the outputs before all shapes are known |
| `te_graph_shared_inputs` | returns the types of the shared inputs that a graph declares |
| `te_model_execute` | computes the outputs |
| `te_model_run` | computes the outputs, or runs a loop, with tensors that the engine keeps |
| `te_model_has_loop` | tells whether only `te_model_run` accepts the model |
| `te_tensor_create`, `te_tensor_type`, `te_tensor_read`, `te_tensor_release` | copy, describe, read and free such a tensor |
| `te_model_release` | frees the model |
| `te_matmul_on_device` | queues a product between tensors in device memory |
| `te_model_check_on_device`, `te_model_execute_on_device` | check for and run a graph between buffers in device memory |
| `te_gpu_set_device` | selects a CUDA ordinal on Linux, the default Metal device (0) on macOS, or CPU with a negative index |
| `te_decode`, `te_decode_on_device` | decode blocks of the column codecs `ALP` and `T64` |
| `te_decode_scratch_bytes` | returns the scratch memory that `te_decode_on_device` needs |
| `te_last_call_memory`, `te_device_constant_bytes` | return the working memory of the last call, and what stays on the device |
| `te_forget_constant` | drops the device copy of a constant with a cache key |
| `te_gpu_set_stream` | like `te_gpu_set_device`, but runs those products on a CUDA stream the caller owns |

Functions that can fail return `TE_OK` or an error code and accept an optional `te_error`.
The version, count, dtype, encoding and memory functions return values directly.

The language of the graphs is described in [`tensor-engine-ir`](https://crates.io/crates/tensor-engine-ir).

## Use from Rust

Rust programs can use the crates below directly, without the C ABI:

| Crate | Purpose |
|---|---|
| [`tensor-engine-core`](https://crates.io/crates/tensor-engine-core) | element types, shapes, batches of rows |
| [`tensor-engine-ir`](https://crates.io/crates/tensor-engine-ir) | the graph and its text format |
| [`tensor-engine-cpu`](https://crates.io/crates/tensor-engine-cpu) | the operators for the CPU |
| [`tensor-engine-runtime`](https://crates.io/crates/tensor-engine-runtime) | runs a graph |

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)
