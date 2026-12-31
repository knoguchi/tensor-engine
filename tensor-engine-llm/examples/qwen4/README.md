# Qwen4 text generation with a bounded weight cache

The optional `qwen4` feature adds a Rust decoder to `tensor-engine-llm`.
Tensor Engine runs the tensor operations for attention, recurrent layers,
expert routing, feed-forward networks and output projection. The example
handles the prompt and greedy generation. Only the independent correctness
check uses llama.cpp.

**Experimental.** The small synthetic checkpoint below has been tested
against llama.cpp on CPU and Metal. The Linux CUDA and experimental
ROCm paths have been cross-checked with Cargo only. The full 35B model
has not been run on a machine with less RAM than the checkpoint.

## Run the small example

From the workspace root, use fixed token IDs with the included checkpoint.
It has random weights and a vocabulary of 64 tokens, so expect a numeric
prediction, not meaningful text.

```sh
cargo run --release --locked -p tensor-engine-llm --features qwen4 --example qwen4 -- \
  tensor-engine-llm/examples/qwen4/tiny "4 9 1 2 7 13 33 19 5 8 10 20" \
  --ids --tokens 1 --cache-mib 0
```

The expected output is `[9]`. The test suite checks every logit at all
12 positions against `tiny/llama.txt` with the weight cache disabled,
with an 8 KiB cache that forces eviction and with a 1 MiB cache.

```sh
cargo test --locked -p tensor-engine-llm --features qwen4 --lib qwen4
```

## Run on a GPU

The default is CPU. For example, on macOS run the same fixture on Metal
with the host weight cache disabled and a 1 MiB device budget.

```sh
cargo run --release --locked -p tensor-engine-llm --features qwen4 --example qwen4 -- \
  tensor-engine-llm/examples/qwen4/tiny "4 9 1 2 7 13 33 19 5 8 10 20" \
  --ids --tokens 1 --cache-mib 0 --device metal --device-mib 1
```

| Platform | Cargo features | Example argument |
| --- | --- | --- |
| macOS | `--features qwen4` | `--device metal` |
| Linux with CUDA | `--features qwen4,cuda` | `--device cuda` |
| Linux with ROCm (experimental) | `--features qwen4,rocm` | `--device rocm` |

Selecting a GPU uses `Session::with_resident_device`. Its graphs run through
`ResidentPipeline`, which caches up to 128 structural execution plans.
On Metal, `Session::prefill_greedy` queues up to four prefix tokens before
waiting when the estimated model fits. Streamed weights and individual
steps drain the queue per token. Readbacks also wait for queued operations.
The pipeline checks for deferred errors at each of these boundaries.
With a device attached, `Session::device_stats` reports plan reuse in
`DeviceStats::plan_hits`. A missing kernel or insufficient
device memory fails the step and resets the sequence. The default device
budget is 512 MiB. Increase it for larger models or longer contexts.

| Work | Where it runs |
| --- | --- |
| Token and n-gram rows | Host locates pages on disk. GPU gathers the rows. |
| Hyper-connections and per-layer embeddings | GPU normalization, gating, convolution, mixing and residual updates |
| Linear attention | GPU QKV convolution, normalization, decay, DeltaNet state update and output gate |
| Indexed attention | GPU rotary transforms, key pooling, top-k group selection, KV gather, attention and gating |
| Mixture of experts | GPU router, projections, SiLU, weighted reduction and shared expert |
| Output | GPU vocabulary projection and greedy top-1 selection |

The GPU retains KV, pooled keys, convolution histories and recurrent state
between tokens. The host handles tokenization, n-gram addresses, rotary
position tables, file I/O and graph submission. Prompt tokens still execute
in sequence. When only the final prediction is needed, earlier tokens
skip the last layer's expert computation. A final indexed attention layer
also skips its query and attention output while updating KV and the index.
Appending KV still copies the growing cache on the device.

When the estimated Float32 model size fits, the GPU gathers selected
experts from a complete layer bank. Otherwise the host reads back only
the selected expert IDs to load their weights. Device weight cache hits
avoid uploads, but the graph still takes host weight buffers. The CLI
reports logical transfers, cache reuse and live state bytes.

For example, the 1 MiB fixture run with `--tokens 8` downloaded 32 bytes
on Metal, one token ID per step. `--logits` explicitly downloads every
score instead. To allow CPU fallback use `--hybrid`, which selects the
portable `Session::with_device` path with host sequence state. A zero
device budget forces CPU execution in that mode.

On Linux, run the hardware regression with the corresponding feature
and test filter. It checks resident and streamed experts, transfer counts,
reset, greedy generation, insufficient memory and hybrid placement.

```sh
cargo test --locked -p tensor-engine-llm --features qwen4,cuda --lib cuda_budget_and_replay -- --ignored
cargo test --locked -p tensor-engine-llm --features qwen4,rocm --lib rocm_budget_and_replay -- --ignored
```

## Run a checkpoint larger than RAM

Use a local [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
directory with its original BF16 shards, `model.safetensors.index.json`,
`config.json`, `generation_config.json` and `tokenizer-compat/tokenizer.json`.
The [weight index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json)
lists about 106 GiB of weights. Keep the files on a fast local disk.

```sh
model=/path/to/Qwen4-35B-A3B
cargo run --release --locked -p tensor-engine-llm --features qwen4 --example qwen4 -- \
  "$model" "What is a tensor?" --tokens 8 --cache-mib 256
```

This runs a single text turn with reasoning disabled. It processes one
token at a time. It supports neither image inputs nor speculative decoding.

`qwen4::Session::open` indexes the shard headers. Each call to `step`
reads embedding rows, projections and selected experts on demand. The
decoder evaluates the output projection in blocks of 4,096 vocabulary rows.
A smaller cache can mean rereading many gigabytes per token.

`--cache-mib` limits retained Float32 weights. Active tensors, temporary
buffers, tokenizer data, recurrent state and the growing attention cache
also use memory. The CLI reports peak cached weights and bytes requested
from shard files. To measure peak resident memory separately, prefix
`target/release/examples/qwen4` and its arguments with `/usr/bin/time -l`
on macOS or `/usr/bin/time -v` on Linux.

## Compare directly with llama.cpp

The two-layer fixture includes recurrent and sparse attention layers,
n-gram embeddings and four experts with two selected per token.
`tiny/reference.gguf` contains the same synthetic weights converted to
Float32 for llama.cpp with a dummy vocabulary. Fixed IDs avoid differences
in chat templates and tokenization.

Build the Rust example above first. The following commands use Homebrew
llama.cpp 1.2.0 and ggml. For other installations, adjust the include and
library paths to a Qwen4-capable build with the extended batch API.

```sh
example=tensor-engine-llm/examples/qwen4
work=$(mktemp -d)
c++ -std=c++17 -I"$(brew --prefix llama.cpp)/include" -I"$(brew --prefix ggml)/include" \
  "$example/compare.cpp" -L"$(brew --prefix llama.cpp)/lib" -lllama -o "$work/compare"
set -- 4 9 1 2 7 13 33 19 5 8 10 20
target/release/examples/qwen4 "$example/tiny" "$*" --ids --tokens 1 \
  --cache-mib 0 --device metal --logits "$work/te.f32"
"$work/compare" "$example/tiny/reference.gguf" "$work/te.f32" "$@"
```

With `--tokens 1`, the new logits file contains one little-endian Float32
vector per input position. Substitute the appropriate TE device for your
build. The comparator uses Float32 KV and runs llama.cpp on CPU by default.
To request GPU offload too, run the following command and verify the
offloaded layer count in llama.cpp's log.

```sh
TE_LLAMA_GPU=1 "$work/compare" "$example/tiny/reference.gguf" "$work/te.f32" "$@"
```

The comparator fails on a top prediction mismatch or a maximum
absolute difference of 0.001 or more. The Rust CPU regression test uses a
tighter tolerance of 0.0001 against the saved values.

Ties at the sparse attention cutoff can select different groups across
implementations. In a separate two-indexer-head fixture, the top predictions
agreed but individual logits differed by up to 0.345. Compare the full
vectors when changing the routing or attention code.

## Measure prompt and decode speed

Use fixed continuation IDs to give both engines the same inputs. This
example uses a 32-token prompt and 16 decode steps. The first timing in
each repeat covers the prompt and its final prediction. Each following
timing covers one continuation token and its prediction. Output columns
are elapsed nanoseconds and greedy ID. Reset keeps weight caches warm.

```sh
ids=$(awk 'BEGIN {for (i=0;i<48;i++) printf "%d ", (4+17*i)%63}')
target/release/examples/qwen4 tensor-engine-llm/examples/qwen4/tiny "$ids" \
  --ids --device metal --bench 32 6
```

### Matrix-vector kernels and prompt execution

The [paired M4 Pro measurements](../../../benchmarks/qwen4/metal-vector.csv)
use the Wide synthetic fixture described below. Each entry gives prompt /
decode tokens per second from the median durations of runs 2–6. The
baseline is the Qwen4 client using the resident pipeline at `2d01562`.
Each run ends with the same 16 fixed continuation tokens.

| Prompt | Pipeline baseline | Optimized TE Metal | llama.cpp Metal |
| ---: | ---: | ---: | ---: |
| 32 | 257.6 / 222.4 | 677.1 / 390.9 | 12,254 / 871.7 |
| 128 | 228.7 / 219.5 | 635.2 / 355.8 | 30,820 / 834.4 |

All greedy IDs agreed. At 128 tokens TE Metal improved by 2.78× on the
prompt and 1.62× on decode. Metal now uses SIMD reductions for matrix-vector
products and finds reusable buffers by capacity. The prompt path queues
multiple tokens and skips unused final-layer outputs. llama.cpp processes
prompt tokens in a batch, which remains a substantial advantage.

A separate Metal trace with three 128-token runs showed two hidden
convolution history downloads per input token in the baseline. The new
path constructs the next history in its own device buffer. Across all
three runs, the only downloads were the 51 four-byte predictions.

### Original measurements

The [M4 Pro timings](../../../benchmarks/qwen4/metal.csv) use six repeats.
The table gives median prompt / decode tokens per second for runs 2–6,
excluding model loading and sequence reset. The llama.cpp reference uses
the [Granite benchmark harness](../../../benchmarks/granite/llama.cpp)
with one CPU thread and Flash Attention disabled. Its CPU path also
performs an unreported warm-up. TE processes prompts token by token.
llama.cpp batches the prompt. Both include greedy selection.

| Synthetic fixture | Prompt | TE CPU | TE Metal | llama.cpp CPU | llama.cpp Metal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | 32 | 4,893 / 4,717 | 258 / 232 | 42,697 / 15,366 | 21,726 / 1,042 |
| Tiny | 128 | 4,994 / 4,867 | 249 / 227 | 53,746 / 15,443 | 76,956 / 1,137 |
| Wide | 32 | 110 / 83 | 146 / 125 | 1,402 / 234 | 12,241 / 818 |
| Wide | 128 | 108 / 82 | 144 / 125 | 1,844 / 233 | 33,318 / 821 |

Wide was a local two-layer random checkpoint with 1,024 hidden units,
eight experts per layer, two active experts and an 8,192-token vocabulary.
Its input IDs used modulus 8,191. Both fixtures fit in memory. Neither
measures full-model throughput or the cost of streaming from disk.

In a separate trace of wide decode after 32 prompt tokens, Metal executed
about 23 command buffers per token. GPU intervals averaged 0.73 ms per
token. A separate host profile found 42% of main-thread samples waiting
for command buffer completion. Set `TE_METAL_TIMELINE=1` to collect trace
intervals on stderr. Trace collection adds overhead.

### Retest with develop at 5df4a24

The [repeat measurements](../../../benchmarks/qwen4/metal-5df4a24.csv)
use the same local Qwen4 code on both base revisions. For the wide fixture
and 128 prompt tokens, the new six-run sweep measured 144.9 prompt and
125.3 decode tokens/s on Metal. llama.cpp Metal measured 33,127 and 845.

A separate comparison alternated the two release binaries in four pairs,
reversing order each pair. Each process ran three times. Across the eight
warm runs per binary, median prompt / decode rates were 143.4 / 126.6
tokens/s before the merge and 144.2 / 123.2 after it. Variation between
runs exceeded the difference. The dense Metal kernels added in this
revision are specific to Granite. Qwen4 still uses the shared TE backend.

### Resident pipeline on Metal

The [paired measurements](../../../benchmarks/qwen4/metal-2d01562.csv)
compare the Wide fixture on the same M4 Pro with and without the
[resident pipeline](../../../benchmarks/performance/README.md#resident-graph-chains-on-metal).
The table gives prompt / decode tokens per second, using median elapsed
times from runs 2–6. The last column gives median host time waiting for
Metal completion per decode token in separate trace runs 2–4.

| Prompt | TE before | TE pipeline | llama.cpp Metal | TE wait before → after |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 149.5 / 129.5 | 253.0 / 221.6 | 9,744 / 748 | 3.41 → 1.06 ms |
| 128 | 146.9 / 127.6 | 237.8 / 196.3 | 33,118 / 837 | 3.51 → 1.19 ms |

At 128 tokens the pipeline reused 15,088 plans in 15,960 graph submissions.
The predicted IDs agreed across all three implementations. Both builds reported
408 bytes of predictions across six runs. These earlier counters excluded
the convolution history transfers identified in the later Metal trace.
