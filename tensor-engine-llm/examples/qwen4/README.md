# Qwen4 text generation with a bounded weight cache

The optional `qwen4` feature adds a Rust decoder to `tensor-engine-llm`.
Tensor Engine runs the tensor operations for attention, recurrent layers,
expert routing, feed-forward networks and output projection. The example
handles the prompt and greedy generation. Only the independent correctness
check uses llama.cpp.

**Experimental.** The small synthetic checkpoint below has been tested
against llama.cpp on CPU and Metal. The small checkpoint also passes the resident execution tests on Linux CUDA.
ROCm has not been validated on physical hardware. The packed 35B text
model has been run with CUDA on a host with less RAM than the checkpoint.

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

On CUDA (SM80+ with cuBLAS), Metal (Apple7+) and ROCm, set
`TE_QWEN4_BF16_MIB=96` to reserve 96 MiB within the device budget
for cached BF16 weights and any conversion scratch. Supported products
accumulate in Float32. Metal keeps activations in Float32. CUDA and
ROCm use BF16 activations for packed matrix products and Float32
activations for matrix-vector products. This optional
mode can change predictions. The default uses Float32 throughout.

Selecting a GPU uses `Session::with_resident_device`. Its graphs run through
`ResidentPipeline`, which caches up to 128 structural execution plans.
`Session::prefill_greedy` batches tokens when all layers before the
final attention layer use linear attention and twice the checkpoint
payload fits in half the device budget. The batch size depends on the
remaining device budget and each stage’s estimated peak storage.

Resident execution offers paired projections to the shared-input planner.
The host weight cache holds adjacent rows in projection order when the
bank fits. The planner can still keep the products separate based on the
device budget, estimated traffic and downstream operations. Inspect
`DeviceStats::products_saved` and `combined_graphs` for cumulative counts.
Set `TE_QWEN4_PROJECTIONS=0` before opening a session to use individual
weights and disable projection batching.

Use `--device cuda --cuda-replay` to let the CUDA backend reuse commands
for stable regions in the resident pipeline. Inspect
`Session::device_stats().unwrap().regions` to distinguish captures, replays
and invalidations from plan hits. `peak_pool_bytes` records the high-water
mark of the resident graph-buffer pool where supported. It excludes
driver resources and the optional BF16 cache. Use `Session::pool_stats()`
for cumulative pool statistics across sequence resets. In benchmark mode,
set `TE_QWEN4_TRACE_POOL=1` to print a `pool` line on stderr after each
sequence. The fields are allocation count, reuse count, reserved bytes,
idle bytes and peak reserved bytes.

For other layouts and streamed weights, prefix execution remains
sequential. It queues up to four tokens between waits for resident
weights and drains after each token for streamed weights. All paths
check for deferred device errors and reset the sequence on failure.
With a device attached, `Session::device_stats` reports plan reuse in
`DeviceStats::plan_hits` and `plan_misses`. The separate `resolution_hits`
field counts reuse of inferred shapes while binding current tokens and
expert IDs. A missing kernel or insufficient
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
between tokens. For layer-major prefill the host packs token and n-gram
rows from the checkpoint. Projections run as matrix products on token
columns. The graph preserves the order of recurrent updates and appends
the final layer’s KV and index entries in chunks. Earlier prompt tokens
skip the final layer’s query, attention result and expert computation.

On CUDA and Metal, batched prefill passes TopK IDs directly to two
grouped matrix products. Both preserve token and choice order. The host
weight cache stores transposed expert banks for this path within its
existing budget. The first use pays for layout conversion. A small cache
can require repacking. Each chunk supports up to 65,535 routes.

`DeviceStats::grouped_dispatches` counts encoded grouped kernels.
Small groups may use direct per-row kernels on the same device.
Set `TE_QWEN4_DEVICE_ROUTES=0` before attaching the GPU to group routes
on the host. Backends without resident grouped products use this fallback.
Sequential steps gather from the resident expert bank when it fits.
Otherwise they download expert IDs to load selected file ranges.
The CLI reports logical transfers, cache reuse and live state bytes.
On CUDA, Metal and ROCm, `DeviceStats::scan_dispatches` counts fused
rank-one scans in the resident path. Each eligible prefix chunk uses
one dispatch, as does each single-step update. The count includes
replayed plans and accumulates across sequence resets.

`--logits` runs sequentially and downloads every score. To allow CPU
fallback use `--hybrid`, which selects the portable
`Session::with_device` path with host sequence state. A zero device
budget forces CPU execution in that mode.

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

### Share a host weight budget across sessions

Create one `WeightReadCache` and pass it to `Session::open_shared` when
opening each query's session. The cache uses the canonical checkpoint
directory as the model namespace. Keep that checkpoint immutable until
the last session closes. Sessions from the same checkpoint reuse
decoded ranges and can share an in-flight read. Different model
namespaces compete for the same byte budget.

Each open model can reclaim a share of the cache. A model can borrow
unused capacity when another model has a smaller working set. In-flight
and borrowed values retain their reservation while active. A read
bypasses retention when reclaiming idle entries cannot make room.
The budget covers retained and reserved decoded weights. Sequence
state, temporary decode buffers, uncached reads and GPU allocations
use their respective memory budgets.

The default constructor, `Session::open`, gives each session a private
cache. The `qwen4` CLI uses the same default. Pass `--shared-cache` to
select the shared-cache policy with the existing `--cache-mib` budget.
To share one budget across queries in an application, pass the same
`WeightReadCache` to each `Session::open_shared` call.
See the [coordinated-cache measurements](../../../benchmarks/performance/coordinated-caches/README.md)
for the concurrent full-model example.

### Use local GGUF shards

The indexer accepts the split Qwen4Exp text layout used by the
Qwen4-35B-A3B UD-Q4_K_XL checkpoint. It needs the GGUF Python package
and a new output directory. It leaves token embeddings, n-gram
embeddings, experts and other large matrices in their original files.
The generated layout file holds smaller tensors in Tensor Engine's
expected head order and normalization convention. Keep the original
shards at their indexed paths.

```sh
example=tensor-engine-llm/examples/qwen4
python3 "$example/index_gguf.py" checkpoint /path/to/model-00001-of-00002.gguf /path/to/model-00002-of-00002.gguf
target/release/examples/qwen4 checkpoint "785 6807 315 9625 374 11"   --ids --device cuda --device-mib 10240 --cache-mib 128 --bench 4 1
```

With an indexed GGUF, pass token IDs or provide the matching compatibility
tokenizer in the index directory. Set `TE_QWEN4_TRACE_STORAGE=1` to report
logical bytes delivered by the file API, Linux physical read bytes, cache
hits and peak host memory. A page-cache hit still counts as a logical
read. Packed blocks are decoded before CUDA execution. For a cancellation
probe, use `--ids` with at least two IDs and `--cancel-after-ms 250` in
place of `--bench`. It starts a decode step after prefill and drops the
session after cancellation.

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

Set `TE_METAL_TIMELINE=1` to collect Metal trace intervals on stderr.
Collect traces separately because tracing adds overhead. The included
checkpoint fits in memory, so its timings do not measure the cost of
streaming a larger model from disk.
