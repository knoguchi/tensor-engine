# Granite CPU comparison

Run the Tensor Engine Granite example and libllama on one sequence with the
same prompt and continuation. This measures the cost of evaluating the graph,
updating the KV cache and choosing the most likely next token. It excludes
tokenization, model loading, weight conversion, graph construction and output
printing. Tensor Engine resolves shapes and constructs its execution plan on
each step, as in the example.

## Running it

Use a trusted, single-file **Granite 3.1 1B A400M Instruct Q8_0** GGUF with
tied embeddings. The reference loader accepts F32 and Q8_0 tensors. Allow
at least 12 GiB of free RAM for the in-memory F32 conversion. No expanded
model is written to disk.

The tested toolchain includes Python 3.13 with gguf 0.19.0 and NumPy 2.5.5,
Rust, a C++17 compiler, pkg-config and Homebrew libllama 1.2.0 with ggml 1.3.0.
The C++ driver uses the extended batch API and POSIX fmemopen. Other versions
of libllama may have different APIs. From the repository root run

```sh
python3 benchmarks/granite/run.py /path/to/granite-3.1-1b-a400m-instruct-Q8_0.gguf \
    --prompt 128 --decode 128 --repeats 5 --output baseline.json
```

Use a fresh output path for every run. The JSON includes the input IDs,
model hash, toolchain, per-step nanoseconds, predictions and summary statistics.
Run the summary tests without a model using
`python3 -B -m unittest discover -s benchmarks/granite`.

## Reading the numbers

- Use one CPU thread, F32 KV and no GPU offload. Flash attention is disabled
  in libllama. The two F32 paths expand the **same** quantized weights before
  timing. The native path keeps llama.cpp's Q8_0 weights and is reported separately.
- The fixture contains the first 640 token IDs from the repository README at
  9a6b403, tokenized with the model and `llama-tokenize --ids`. Supply a longer
  whitespace-separated ID file with `--tokens` for longer contexts.
- Each pass starts from an empty cache. Discard one full warmup. The first
  call processes the entire prompt and predicts one token. Subsequent calls
  process one fixed input token each, even when predictions differ. Position
  zero in the mismatch list is the prediction after the prompt.
- Report the median of per-pass throughputs. Decode throughput divides the
  number of single-token calls by their total time. Latency percentiles pool
  the measured decode steps. The ratio divides Tensor Engine throughput by
  llama.cpp F32 throughput. A value above one favors Tensor Engine.
- Matching top-1 IDs do not establish equality of all logits. This is a
  fixed-input workload with one thread, so it cannot predict the throughput
  of unconstrained generation, GPU execution or a multithreaded server.
