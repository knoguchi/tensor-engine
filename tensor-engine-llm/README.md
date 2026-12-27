# tensor-engine-llm

Build a Granite mixture-of-experts graph and manage a separate key-value
(KV) cache for each sequence. The crate depends on the core types, IR
and runtime. The generic crates do not depend on this crate.

`Op::lower` expands RMS normalization, SiLU times up, rotary position
embeddings and grouped-query attention into the existing F32 graph language.
The output of `Granite::graph` can be serialized and loaded through the C ABI.
Execution uses the CPU runtime. Each successful step replaces the full KV
cache, so the cost of copying that cache grows with the sequence.

## Run Granite

From the workspace root, use Python with NumPy and gguf to export the
Granite 3.1 1B A400M Instruct model with tied embeddings. Allow about 5 GiB
of disk space for the expanded F32 weights.

```sh
python3 tensor-engine-llm/examples/granite/export.py granite-3.1-1b-a400m-instruct-Q8_0.gguf model
cargo run --release -p tensor-engine-llm --example granite -- model 40 1318 18926 432 971
```

The numbers after the directory specify the prediction count and prompt
token IDs. The Rust example writes `model/graph.txt`. To run that graph in C
with the same weights and prompt, follow the build instructions in
[granite.c](examples/granite.c).

## Example

```rust
use tensor_engine_llm::Granite;
use std::fs;

fn predict() -> Result<u32, Box<dyn std::error::Error>> {
    let metadata = fs::read_to_string("model/model.txt")?;
    let model = Granite::read(&metadata, fs::File::open("model/weights.bin")?)?;
    let mut session = model.session();
    let first = session.step(&[1318, 18926, 432, 971])?;
    Ok(session.step(&[first])?)
}
```

A session borrows the model. Start a new session for each independent
sequence. An unsuccessful step leaves its previous state intact.

Run `cargo test --locked -p tensor-engine-llm` for the small model tests.
The [llama.cpp comparison](../benchmarks/granite/README.md) streams weights
into memory and replays fixed tokens.

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)
