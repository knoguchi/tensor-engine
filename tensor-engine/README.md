# tensor-engine

[![crates.io](https://img.shields.io/crates/v/tensor-engine.svg)](https://crates.io/crates/tensor-engine)
[![docs.rs](https://docs.rs/tensor-engine/badge.svg)](https://docs.rs/tensor-engine)

A tensor library that runs inside a database. It multiplies matrices and runs graphs of tensor operations over
batches of rows, through a C ABI.

- **Any database that can call C can use it.** It knows nothing about SQL or tables.
- **The caller owns the memory.** Inputs are read in place, and results are written into buffers that the caller
  allocates.
- **Calls keep no state**, so a database can run them on any thread and in any order.
- **A graph is text**, so a new computation needs no new code. The operators are enough for a complete
  [language model](https://github.com/knoguchi/tensor-engine/blob/main/tensor-engine/examples/granite.c).

## Build

```bash
git clone https://github.com/knoguchi/tensor-engine
cd tensor-engine
cargo build --release -p tensor-engine
```

This makes the static library `target/release/libtensor_engine.a`. The header is
[`tensor-engine/include/tensor_engine.h`](https://github.com/knoguchi/tensor-engine/blob/main/tensor-engine/include/tensor_engine.h).

A database that already links a Rust library can add this crate to it instead. The C functions are then part of that
library:

```toml
[dependencies]
tensor-engine = "0.1"
```

```rust
pub use tensor_engine::*;
```

## Example

This graph is a linear classifier. It returns the probabilities of 2 classes for each row of 3 features:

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
    const float weights[] = {1, 0, 0, 1, 1, 1};
    const float bias[] = {2, 0};
    const float features[] = {1, 2, 3, 0, 3, 0}; /* two rows */
    const uint64_t weights_shape[] = {3, 2}, bias_shape[] = {2}, features_shape[] = {3};
    te_error error;

    const te_weight shared[] = {
        {{TE_FLOAT32, 2, weights_shape}, weights, sizeof weights},
        {{TE_FLOAT32, 1, bias_shape}, bias, sizeof bias},
    };
    te_model *model;
    if (te_model_load(graph, strlen(graph), shared, 2, &model, &error) != TE_OK) {
        fprintf(stderr, "%s\n", error.message);
        return 1;
    }

    /* The type and size of the result, known before there is any data. */
    const te_descriptor input_type = {TE_FLOAT32, 1, features_shape};
    te_model_result type;
    int32_t code = te_model_resolve(model, &input_type, 1, 2, &type, 1, &error);

    float result[4];
    if (code == TE_OK && type.byte_len == sizeof result) {
        const te_batch input = {input_type, features, sizeof features, 2, 0};
        const te_batch_output output = {{type.dtype, type.rank, type.shape}, result, sizeof result, 2};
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

| function | what it does |
|---|---|
| `te_abi_version` | returns the version of the ABI, to compare with `TE_ABI_VERSION` |
| `te_matmul_resolve` | returns the type and size of a product |
| `te_matmul` | multiplies |
| `te_model_load` | prepares a graph, with weights that stay in the caller's memory |
| `te_model_input_count`, `te_model_output_count` | return the number of inputs and outputs |
| `te_model_input_dtype`, `te_model_output_dtype` | return their element types |
| `te_model_resolve` | returns the types and sizes of the outputs |
| `te_model_execute` | computes the outputs |
| `te_model_release` | frees the model |

The functions return `TE_OK` or an error code, and write a message to `te_error`.

The language of the graphs is described in [`tensor-engine-ir`](https://crates.io/crates/tensor-engine-ir).

## Use from Rust

Rust programs can use the crates below directly, without the C ABI:

| crate | contents |
|---|---|
| [`tensor-engine-core`](https://crates.io/crates/tensor-engine-core) | element types, shapes, batches of rows |
| [`tensor-engine-ir`](https://crates.io/crates/tensor-engine-ir) | the graph and its text format |
| [`tensor-engine-cpu`](https://crates.io/crates/tensor-engine-cpu) | the operators for the CPU |
| [`tensor-engine-runtime`](https://crates.io/crates/tensor-engine-runtime) | runs a graph |

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/main/LICENSE)
