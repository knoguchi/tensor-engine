# Comparing Granite with llama.cpp on CPU

Run the Tensor Engine Granite example and libllama on one sequence with the
same prompt and continuation. This measures the cost of evaluating the graph,
updating the KV cache and choosing the most likely next token. It excludes
tokenization, model loading, weight conversion, graph construction and output
printing. Tensor Engine resolves shapes and constructs its execution plan on
each step, as in the example.

## Run the benchmark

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

## Interpret the results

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

## Baseline on Apple M4 Pro

Measured at `d772368` on top of `develop` at `9a6b403`, with 48 GiB unified
memory, macOS 27.0.1, rustc 1.100.0, Apple clang 21.0.0 and the library
versions above. Use the command above and repeat with `--prompt 512` and
a different report path. Each row covers five passes of 128 decode steps
after one warmup. Model SHA-256
`087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8`.

| Input tokens | CPU implementation | Prefill tok/s | Decode tok/s | First token ms | Decode p50 ms | Decode p95 ms | Top-1 matches with engine |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | Tensor Engine F32 | 33.25 | 16.19 | 3,850 | 61.64 | 62.67 | — |
| 128 | llama.cpp F32 | 27.02 | 25.96 | 4,737 | 38.16 | 41.31 | 129/129 |
| 128 | llama.cpp Q8_0 | 186.20 | 100.75 | 687 | 9.79 | 10.59 | 127/129 |
| 512 | Tensor Engine F32 | 33.42 | 14.68 | 15,319 | 67.70 | 72.05 | — |
| 512 | llama.cpp F32 | 25.87 | 23.88 | 19,788 | 41.87 | 42.86 | 129/129 |
| 512 | llama.cpp Q8_0 | 131.23 | 74.38 | 3,901 | 13.45 | 13.63 | 126/129 |

At matched F32 precision, Tensor Engine reached 1.23× and 1.29× llama.cpp
prefill throughput, and 0.62× and 0.61× its decode throughput. Across the five
passes, F32 decode rates ranged from 16.17 to 16.25 vs 25.90 to 26.04 tok/s
at 128 input tokens and 14.59 to 14.87 vs 23.64 to 23.98 tok/s at 512.

Two experiments can separate costs that the overall numbers cannot identify.

1. Keep the weights quantized in the engine and check predictions again.
   The native llama.cpp run changed top-1 at positions 11 and 107 for the
   shorter input and 13, 25 and 30 for the longer one.
2. Compare the current full-cache output with an append-only KV cache.
   The example returns 2 × 24 layers × 8 KV heads × 64 elements × 4 bytes
   per cached token. Over 128 decode calls that totals 2,310 MiB of logical
   cache output at prompt length 128 and 6,918 MiB at 512. These are
   calculated output sizes. Profiling is needed to establish memory traffic
   and the fraction of latency spent on copies.
