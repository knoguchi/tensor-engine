# tensor-engine-llm

Use `Op::lower` to add RMS normalization, SiLU gating, rotary position
embeddings or grouped-query attention to a portable Float32 graph. These
operations use the same graph builder and runtime as other Tensor Engine
applications. They work independently of any model loader or tokenizer.

The examples show two ways to integrate a model.

- [Qwen4](examples/qwen4/README.md) uses `qwen4::Session` for text
  generation with portable CPU and GPU graphs. It reads weights and selected experts on demand
  so the checkpoint can be larger than physical memory.
- [Granite](#run-granite) builds a complete mixture-of-experts graph in
  Rust. The crate provides model-specific weight loading, inference
  sessions and a separate key-value (KV) cache for each sequence.

## Granite graphs and sessions

The output of `Granite::graph` can be serialized and loaded through the C ABI.
That graph retains the original full-cache input and output for C callers.

CPU and generic device sessions use `Granite::session_graph`. Each layer stores keys and
values separately in token order on the host. A step returns just the
new slices with shape `[new tokens, KV heads, head width]`. After all
outputs succeed, the session appends those slices to growable buffers.
Attention still assembles the current context for each layer. The default
session runs on CPU.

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

## Run with a device budget

On Linux with CUDA, use the same exported directory and pass a budget
in MiB. The first step includes weight uploads.

```bash
cargo run --release --locked -p tensor-engine-llm --features cuda --example granite -- \
    --cuda-mib 6144 model 40 1318 18926 432 971
```

The example uses `model.cuda_session(&mut gpu)?` on Linux with the
`cuda` feature. It combines each RMS normalization, pairwise rotary
embedding, SiLU times up and scaled residual addition into one CUDA
kernel. Kernel selection uses the graph built with this model. If a
replacement cannot fit, the runtime executes the original operators
under the same budget. Parallel reduction can change F32 rounding.

Use `Granite::device_session` to run supported graph operations on a
device such as `tensor_engine_cuda::Device`. The budget covers retained
weights, temporary device buffers and workspace. A zero budget clears
device weights and runs the step on the CPU.

```rust
use tensor_engine_llm::Granite;
use tensor_engine_runtime::Device;
use tensor_engine_core::TensorError;

fn predict_on<D: Device>(model: &Granite, gpu: &mut D) -> Result<u32, TensorError> {
    let mut session = model.device_session(gpu);
    let budget = 6144usize * 1024 * 1024;
    let first = session.step(&[1318, 18926, 432, 971], budget)?;
    session.step(&[first], budget)
}
```

The device session binds one immutable model to one device. Only the
weight inputs have cache keys. Tokens, angles, masks, positions and the
KV cache change between calls. Use `reset()` to start another sequence
with empty KV state and keep resident weights. Inspect `cached_bytes()`
between calls. A failed step preserves sequence state but may clear
the device cache.

CUDA handles supported dense operations and selected expert products.
Budget for the full bank of weights for each expert projection. Reductions and
softmax run on the device too. Steps that do not fit run on the CPU.
Multi-token steps can stream banks through the cache. Single-token steps
prioritize dense weights, then assign complete gate, up and down groups in
layer order. Excess groups stay on the CPU. The runtime checks available
space for activations and scratch on each operation.
Call `set_profiling(true)` before a step and `profile()` afterwards for
per-node times, transfer counts and placement. Look up IDs in
`session_graph()` and use `OpProfile::fused` for the replacement name.
The [CUDA comparison](../benchmarks/granite/README.md#granite-fusion-and-kv-updates)
measures this mixed execution path.

## CUDA Graphs for decode

On Linux, `cuda_session` can capture a single-token step once all model
weights and the KV cache are resident. The session checks that the budget
also covers fixed scratch buffers, input and prediction. It captures on a
private nonblocking stream, then submits the graph once per token. Each
submission uploads a UInt32 token ID and its absolute position. The host
waits for the four-byte prediction before advancing the sequence.

The graph uses the tied weight matrix for input embedding and output
logits. The embedding kernel gathers and scales the selected columns.
A rotary kernel computes one table of sine and cosine pairs on the GPU
using double-precision angles and F32 outputs. Every layer reads that
table and the current position. The ordinary resident path uses the same
kernels and passes the position as a launch argument.

Changing the budget, growing KV, passing a multi-token batch, toggling
profiling or resetting the sequence discards the capture before any
storage can move. The next eligible step captures again. The specialized
path supports embedding and expert hidden widths divisible by 64, up to
32 experts and the resident attention shapes. Other shapes, external
streams, partial placement and per-node profiling use ordinary execution.

`graph_counts()` returns cumulative successful captures and launches
across resets. The first execution counts as a launch. See the
[measured reuse and input traffic](../benchmarks/granite/README.md#cuda-graphs-and-device-inputs).

## Resident KV and CUDA attention

On Linux, `cuda_session` reserves F32 KV storage before placing weights.
Use `kv_bytes()` for the allocated capacity and `cached_bytes()` for
weights. Each token needs two vectors per layer and KV head. Capacity
grows to a power of two when the budget permits. Growth copies the
committed prefix on the device or stages it through host memory if the
two allocations cannot coexist.

Each layer rotates and appends new keys and stores new values. The
`CudaAttention` profile entry covers that launch and a second launch
that rotates queries, reads the visible prefix and combines tiles with
online softmax. The [64-wide prefill path](#cuda-prefill-attention)
uses 32- or 64-key tiles. The fallback uses 256-key tiles. The first layer
also builds the rotary table.
Query heads share KV heads. The session
advances the sequence only after every layer succeeds. It returns
only the prediction and skips the host mask and KV outputs.

If the cache and attention operands cannot fit together, the session
copies the committed prefix to the host and uses the ordinary session
graph. A larger budget can move that prefix back on the next step.
Head widths above 256 use the host cache. `reset()` releases KV storage
and keeps cached weights. See the [Granite results](../benchmarks/granite/README.md#resident-kv-and-cuda-attention).

## CUDA routing and token selection

For up to 32 experts, `Granite::cuda_session` uses one warp per token.
`RouteTopK` ranks the router logits in descending order. Equal values
prefer the lower index and NaNs follow all numbers. `RouteWeights`
reads the selected logits in rank order and applies stable softmax.
The projections and residual kernel can consume the indices and
probabilities on the same stream. Wider routers use the portable graph.

At the end of a step, `LastRow` copies the last hidden row on the device.
`TokenTop1` reduces the vocabulary logits to one UInt32 prediction with
the same tie rules. With resident KV and enough space for these operations,
the session only downloads the four-byte prediction. The planner checks
each replacement separately and can retain the portable operations under
memory pressure. See the [routing measurements](../benchmarks/granite/README.md#cuda-routing-and-token-selection).

## Grouped expert products

For a multi-token step, `Granite::cuda_session` considers the gate, up
and down projections separately. It uses the grouped F32 kernel when
the average number of routes per expert is at least eight and the
dimensions fit the CUDA grid. This threshold is a heuristic. With
32 experts and eight choices per token it starts at 32 tokens.
Shorter multi-token steps use the generic selected product. The runtime
can still place products on the CPU under memory pressure.

Each group of four CUDA blocks handles one expert and 64 output columns
in a chunk of up to 1,024 (token, choice) pairs. Each block builds the
same ordered list of matching rows using warp ballots and prefix sums.
The blocks divide 32-row tiles among themselves, so a heavily used
expert can run several tiles concurrently. Aligned rows use four-float
loads. Scalar loads handle irregular widths.

Gate and up read the input token row. Down reads the corresponding
choice's hidden row. Each result goes directly to its original position.
The operation needs the full weight bank but no additional global
buffer for sorting, packed activations or reordered outputs.

For single-token decode, the Granite kernel handles matrices whose input
width is a multiple of 64 and output width is a multiple of 32. Eight
warps split the dot products across 32 adjacent columns. The model loader
checks the router width against each bank and TopK supplies the indices.
The kernel guards the index on the device without reading a status flag
back to the host. Other shapes use the generic checked implementation.

When both gate and up banks fit alongside the token, routes and output,
aligned single-token steps use `ExpertGateUp`. Each block loads the same
input for both projections, reduces both dot products and applies SiLU
times up before storing the hidden vector. The down projection still uses
`SelectedMatMul`. Smaller budgets can fall back to separate projections.
See the [decode comparison](../benchmarks/granite/README.md#ordered-cuda-execution-and-decode-fusion).

Check `OpProfile::fused` for `GroupedExpertGEMM`, `ExpertGateUp` or `SelectedMatMul`.
The CSV keeps the same operation names for comparisons with
[previous runs](../benchmarks/granite/README.md#expert-kernel-optimization).
The generic selected implementation also appears as `SelectedMatMul`
in the CSV.

## Expert weighting and residual addition

On CUDA, `Granite::cuda_session` can combine the MoE output in a single
`ExpertResidual` operation during both prefill and decode. Each thread
computes one feature for one token. It multiplies each down projection
by its routing probability, sums in choice order, applies the residual
scale and adds the input from before feed-forward normalization.

The kernel reads the original choice order produced by either expert
product path. It needs the residual, down projections, routing weights
and result on the device. It uses no additional global workspace. With
resident inputs and CUDA routing, this step needs no host transfers.
CPU routing or a CPU projection can require uploading probabilities
or the down output. If the full operation cannot fit, the runtime
uses the portable graph expansion. The C graph keeps its original nodes.

See the [transfer and timing comparison](../benchmarks/granite/README.md#expert-weighting-and-residual-addition)
for the effect on a full Granite sequence.

## Resident Granite on Metal

Enable the `metal` feature on Apple silicon. Use the same packed export as
the CUDA example below. The Metal path supports tied embeddings, 64 values
per head, 32 experts and hidden widths divisible by 32. Unsupported shapes
return an error. All transformer layers and greedy selection run on Metal.
The host manages request IDs and physical page lists.

```rust,ignore
use tensor_engine_llm::MetalGranite;
let meta = std::fs::read_to_string("granite-q8/model.txt")?;
let weights = std::fs::File::open("granite-q8/weights.bin")?;
// 64 shared KV pages of 16 tokens, at most 128 new tokens per batch.
let mut gpu = MetalGranite::read(&meta, weights, 64, 128)?;
let first = gpu.batch(&[(7, &[40, 1318, 18926])])?;
// Decode request 7 alongside a new prompt. Outputs follow request order.
let next = gpu.batch(&[(7, &[first[0]]), (9, &[432, 971])])?;
gpu.cancel(7);
gpu.cancel(9);
```

Append long prompts in chunks that fit the batch capacity. Each call waits
for completion. Cancel between calls to return pages to the pool. If the
pool fills, retry after releasing another request. Check `gpu.stats()` for
the current page count, allocation sizes and cumulative logical I/O.

## Resident Q8_0 weights

On Linux with CUDA, export a Granite MoE model with tied embeddings,
Q8_0 matrices and F32 router and normalization weights. Use a separate
directory for this format.

```bash
python3 tensor-engine-llm/examples/granite/export.py "$MODEL" granite-q8 --q8
cargo run --release -p tensor-engine-llm --features cuda --example granite -- \
    --cuda-mib 6144 granite-q8 40 1318 18926 432 971
```

`GraniteQ8::read` expects the `granite-q8_0-v1` header. Positions count
logical elements. Each packed tensor contains output-major signed bytes
followed by one original binary16 scale per 32 codes. Expert matrices
share one scale array per tensor. The exporter preserves the GGUF values
without requantization. The portable F32 export remains the default.

`GraniteQ8::cuda_session` uploads the bank once. Call `Q8Session::step`
with a nonempty slice of token IDs. The result is the prediction for the
last row. A reset keeps the bank and clears the KV cache and decode graph.
Weights, KV and workspace must fit the session budget. Use the F32
session for mixed CPU and GPU placement or portable graph export.

The packed path supports up to 32 experts per layer, a head width up to
256 and multiples of 64 for embedding, combined KV width and expert
hidden size. Prefill uses Tensor Cores for dense and grouped products.
Each warp converts activation pairs to FP16 in registers and represents
the signed codes exactly in FP16. Four K=8 products accumulate into an
F32 partial sum before applying the original scale for each block of 32.
Activations must fit the FP16 range. Rounding can affect routing and
predictions. The activation buffers and KV cache remain F32.
Decode uses one warp per output feature, combines gate and up projections
and replays a CUDA Graph while KV addresses stay stable. Both read the
packed bank directly and accumulate in F32. Only the current tile or
register values are expanded. The embedding lookup and tied output
projection share the same allocation.

See the [Granite benchmark](../benchmarks/granite/README.md#resident-q8_0-weights)
for throughput, weight memory and prediction comparisons.

### Integer matrix products

Use `GraniteQ8::cuda_session_q81` with the same packed export and budget
to quantize matrix inputs on the GPU. The example selects this option
when `GRANITE_Q81` is set. Leave it unset for the FP16 prefill path.

```bash
GRANITE_Q81=1 cargo run --release -p tensor-engine-llm --features cuda \
    --example granite -- --cuda-mib 6144 granite-q8 40 1318 18926 432 971
```

Each group of 32 activations uses the maximum absolute value divided by
127 as its scale. A zero block produces zero codes and scale. Each row
stores signed bytes followed by FP16 pairs of scale and scaled code sum.
The symmetric Q8_0 weights only require the scale. Packing shares one
budgeted scratch allocation across layers. RMSNorm packs the projection
input and retains the F32 values for routing. KV storage stays F32.

Dense and grouped prefill products use signed INT8 Tensor Core instructions.
Decode uses DP4A and computes Q, K and V in a single launch. The final
vocabulary projection also uses DP4A because it only reads the last row.
Integer partial sums are rescaled and accumulated in F32. Quantization
may change routing and predictions. See the [fixed-token comparison](../benchmarks/granite/README.md#q8_1-activations).

### Shared activation kernels

The CUDA header `kernels/activations.cuh` contains row operations shared
by dense and routed feed-forward layers. These internal kernels take
contiguous matrices and sizes. They require no model configuration,
expert IDs or tokenizer. A caller may flatten batch and token dimensions
into rows, or use one row per token and expert choice.

Use `swiglu_q81` when the next matrix product consumes Q8_1. It computes
`SiLU(gate) * up` from two F32 inputs with identical shape and packs the
result directly. Each row has a multiple of 32 columns. Allocate 36 bytes
per 32 columns, with signed codes followed by scale and sum pairs in each
row. For a consumer that requires F32, use `silu_mul`. The CUDA tests
compare the fused output byte by byte with `silu_mul` and `quantize_q81`.
These are internal LLM building blocks. The portable tensor IR and C ABI
are unchanged.

## CUDA prefill attention

For 64-wide heads and at least 64 queries, four warps share a tile
of 32 keys and values across 64 queries of one head. Each warp rotates
16 queries and computes both matrix products with SM75 FP16 Tensor Core
instructions. The online softmax, accumulators and persistent KV cache
stay in F32. The kernel rounds Q, K, V and softmax weights to FP16
on chip. It expects finite activations within half range. Rounding can
change close token rankings. The block tracks NaNs in V along the
causal boundary so masked future values cannot contaminate earlier rows.
Scratch space is 9472 bytes of shared memory per block. No score matrix
or half cache is allocated in device memory.

For 2 through 63 queries at width 64, the F32 kernel shares each
64-key tile across four queries. Both kernels rescale the previous
weighted sum and denominator whenever the running maximum increases.

The causal limit includes any prefix from earlier steps and advances
independently for each query. Only valid rows of the final block are
written. Other head widths use the original multi-token kernel.

## CUDA decode attention

For one query token, each CUDA block handles one query head and a
contiguous slice of its visible KV history. Each slice produces a local
maximum, a softmax denominator and a weighted value vector. A second
kernel rescales these partial sums to the same maximum and normalizes
the output. The partial sums use the logits buffer before the vocabulary
projection. No additional device allocation is required.

The graph uses a fixed partition count based on KV capacity and available
scratch space. Each replay reads the current position from the rotary
table. Empty slices contribute zero. Single-token queries with head widths
outside 32, 64, 128 and 256 or room for fewer than four partitions use
the original attention kernel.

## CUDA decode routing

For one token with packed Q8_0 model weights and embedding width at least
1024, the F32 router splits the inner dimension over 32 blocks. Each block
produces one partial score per expert. These 32 rows reuse the attention
output buffer after projection. One warp per expert then ranks its
candidate with a ballot. The first warp normalizes the selected scores
in rank order. No additional device memory or host synchronization is
required.

The parallel F32 sums can change close scores. Ties still prefer lower
expert indices, and NaNs rank after numbers. Smaller embeddings, F32
models and multi-row FFN batches keep the original routing path.

## CUDA prefill dense products

Granite uses the same `tensor_engine_cuda::Q81Gemm` selector and
kernels as the [generic CUDA backend](../tensor-engine-cuda/README.md#q8_1-activations-and-q8_0-weights).
The model exporter already separates weight codes and scales. Fused
normalization and packing write Q8_1 directly into session scratch.

On the Q8_1 path, Q, K, V and attention output projections share
activation and weight data across eight warps per block. Each stage
loads 128 signed codes and four FP16 scales per row. INT8 Tensor Core
products cover 32 codes before rescaling and accumulating in F32.
The block reuses shared memory after all warps finish each stage.

| Query rows | Output tile | Shared memory per block |
| ---: | ---: | ---: |
| 2–128 | 32 × 32 | 9 KiB |
| 129–512 | 32 × 64 | 13.5 KiB |
| 513 and above | 64 × 128 | 27 KiB |

The smaller tiles keep more blocks available for short prompts. A
projection with an output width divisible by 64 but not 128 uses the
32 × 64 tile for long prompts. A partial final row tile repeats the
last input row for aligned loads and suppresses invalid stores. Inner
widths that cannot fill a 128-code stage use a masked warp kernel.
Single-token decode and the final vocabulary projection retain DP4A.

## CUDA prefill expert products

Granite calls the [CUDA backend](../tensor-engine-cuda/README.md#grouped-q8-products)
to group assignments once and reuse the descriptors for both products.
Down uses the backend's F32 output kernel. Gate and up share the same
tile implementation with a fused SwiGLU output stage in this crate.

With Q8_1 activations, each block of eight warps computes a 64-row
by 128-column tile. One routing pass groups up to 8192 assignments at
a time into 64-row descriptors.

For Q8_1 prefill, `cuda_session_q81` chooses the Down kernel on each
call. Below 2048 input tokens it materializes expert rows and sums in
selection order. From 2048 tokens it accumulates weighted results
inside Down using F32 atomics. The latter needs one accumulator per
token and reserves enough space for the last single-token layer.
Single-token decode is unchanged. Atomic addition order can affect
rounding and top-1 predictions.

To force a path use `cuda_session_q81_ordered_down` for reproducibility
or `cuda_session_q81_fused_down` for smaller prefill scratch. In the
CUDA example set `GRANITE_Q81=1` for automatic selection or choose one
of `GRANITE_ORDERED_DOWN=1` and `GRANITE_FUSED_DOWN=1` to override it.

Each block stages 64 activation rows and 128 weight rows. A stage
contains 64 signed codes and two FP16 scales per row. Each warp
accumulates 16 rows by 64 columns with signed INT8
Tensor Core products and F32 rescaling. For gate and up, the first 32
columns of each warp hold gate and the other 32 hold up. The warp
computes SwiGLU and reuses shared memory to pack the result into Q8_1
blocks. Down reads those blocks directly. No separate gate or up matrix
is written to global memory. Down also supports a final 64-column tail.

The build produces a separate compute_80 PTX module for the two
expert products. Ampere and newer devices use the pipelined kernels
above 4096 routed assignments (tokens × selected experts). Smaller
batches and SM75 use synchronous copies and a single 13,056-byte tile.
This crossover was measured on an RTX 4070 Ti SUPER.
The asynchronous path uses two 13 KiB tiles per Gate/Up block and
three per Down block. Each thread resolves its input and weight
pointers once. It issues 16-byte
copies of aligned codes and smaller copies for scales and Q8_1 rows
with only 8-byte alignment. Gate/up permits L1 caching of token
rows shared by multiple experts. Down bypasses L1 on 16-byte copies
because each route has a separate activation row. Its 128-byte L2
prefetch hint targets adjacent 64-code stages.

Each 8192-route chunk groups rows by expert. Down visits a given
tile position across chunks before moving to the next position.
When the chunks have similar expert counts this shortens the interval
between reads of the same weights. The permutation leaves the route
descriptors and output indices intact.

Gate/Up issues the first copy group before the loop and waits for
all pending copies before loading one tile ahead. Down primes two
groups and uses `cp.async.wait_group 1` to allow the next tile to
remain in flight while issuing copies two tiles ahead. In Down an empty
group follows the last real group, even for a single tile. This lets the
same wait drain the pipeline. Each iteration waits for
the current copy group and synchronizes the block before reusing the
previous tile. Each tile holds 12 KiB of codes and 1 KiB of
scales and sums. XOR permutation distributes eight 16-byte row
fragments across 32 shared banks. One `ldmatrix.x4` reads a complete
activation fragment or two adjacent weight fragments. Both paths
rescale after every 32 codes and accumulate in F32.

The last Gate/Up iteration skips the prefetch. Its entry barrier frees the
other tile for packing, so each warp can transpose its own 8 × 32
values there without another block barrier. A warp barrier protects
the second use of that space. The synchronous path keeps the block
barrier after each iteration because it has only one tile.

The packed session returns a prediction for the last row. Once every
prompt row has updated the last layer's KV cache, the last FFN only needs
that row. It uses the single-token router and expert kernels, leaving
the complete KV history available for subsequent steps.

## Prepared CUDA sequences

For repeated prompt lengths on one CUDA device, consume a contiguous
Q8_1 session with `session.prepare_replay(&[128, 512], 640)?`. The second
argument limits the total tokens in a sequence. One-token decode is
always included. Each distinct row count gets a CUDA graph, with generic
Q8 products and model kernels in stream order. The same backend
`RowGraphs` cache also serves the general Float32 and Float64 graph pipeline.

Call `step(tokens)` with one of the prepared lengths. The token IDs and
current position are inputs to each launch. `reset()` discards the prefix
while keeping the executables, fixed KV capacity, weights and scratch.
Only the new prefix is visible to attention. Drop the prepared session to
free those resources. `graph_counts()` reports executable and launch counts.
An unknown row count, invalid token or overlong sequence fails before upload.

The plan reserves the largest required size of each scratch buffer across
shapes. Preparation fails if the weights, fixed KV and scratch exceed the
session budget. Use the ordinary session for variable shapes, paged KV or
expert parallelism. Use `prepare_direct` for the same buffers with separate
kernel launches. See the [comparison on black](../benchmarks/granite/README.md#mixed-graph-replay).

## Paged KV cache

Granite CUDA Q8 sessions default to contiguous storage. To bound physical
KV capacity across independent sessions, create one pool on their device
and enable paging before submitting tokens.

```rust,ignore
let pool = model.kv_page_pool(&device, 512)?;
let mut session = model.cuda_session_q81(&device, 3usize << 30)?;
session.enable_paged_kv(&pool, 4224)?;
let prediction = session.step(&prompt)?;
session.cancel();
assert_eq!(pool.stats().active, 0);
pool.trim();
```

Clone the pool for workers on the same device. Each sequence has a stable
device address table with eight bytes per 16 tokens of maximum length.
The pool allocates pages on demand. Each page holds all layers of F32 keys
and values for 16 tokens. Attention follows the table directly, so growing
the cache preserves existing pages and the captured decode graph.

The session budget includes its weights, scratch, address table and active
pages. Budget for idle pages separately using the pool limit and
`stats().page_bytes`. If a step exceeds a limit, it returns
`ResourceExhausted`. Retry after another sequence releases pages if the
pool was full. Each session owns its weights and stream.

Check cancellation between synchronous steps. Calling `cancel()` or
`reset()` clears the sequence and returns its pages to the pool while
retaining the weights and paging configuration. Dropping a session also
returns pages. Use `trim()` to free idle pages or `disable_paged_kv()` to
end the sequence and restore contiguous allocation. See the
[concurrent measurements](../benchmarks/granite/README.md#paged-kv-cache).

## Continuous batching

On Linux with CUDA, a Granite Q8 batch shares one weight bank and page
pool. Each request has its own history and position. The caller can
submit and cancel requests between synchronous iterations.

```rust,ignore
// Allow eight requests, 64 prompt rows per request per step and 512 pages.
let mut batch = model.continuous_batch(&device, 3usize << 30, 8, 64, 512)?;
let first = batch.submit(&prompt, 128, Some(eos))?;
let events = batch.step()?;
let second = batch.submit(&another_prompt, 32, None)?;
batch.cancel(first);
while batch.active() > 0 {
    for event in batch.step()? {
        println!("{} {} {}", event.id, event.token, event.finished);
    }
}
```

Each step packs one chunk per unfinished prompt and one token per decoding
request into shared projections and expert products. Attention uses each
request's own page table. Greedy sampling emits the first token after the
last prompt chunk. An empty event list can mean prefill is still running.
EOS, the generation limit and cancellation release the slot and pages.

Admission reserves enough pages for the prompt and all but the final
generated token. Physical allocation is lazy. Keep pending prompts in
the caller and retry after a slot or pages become available. A prompt
that exceeds the entire pool needs a larger pool or shorter generation.
The device budget must cover weights, the full pool, address tables and
the largest iteration's scratch buffers. The packed path launches eagerly
and may produce [different greedy choices](../benchmarks/granite/README.md#continuous-batching)
from a single-session CUDA Graph.

## Expert parallelism

Use `GraniteQ8::expert_parallel_batch` for a continuous batch spanning
CUDA devices. The primary owns the embeddings, attention, KV pages,
routing, residuals and output projection. Every device, including the
primary, owns a disjoint range of experts per layer. Ranges can differ
by one expert. The coordinator uploads each expert's Q8 codes and scales
only to its owner.

```rust,ignore
let primary = tensor_engine_cuda::Device::with_ordinal(0)?;
let peers = [(1usize, 1usize << 30)];
let mut batch = model.expert_parallel_batch(
    &primary, 1usize << 30, &peers, 4, 64, 64,
)?;
batch.submit(&prompt, 32, Some(eos))?;
while batch.active() > 0 {
    for token in batch.step()? {
        println!("{} {}", token.id, token.token);
    }
}
println!("{:?}", batch.expert_stats());
```

Each peer entry specifies a visible CUDA ordinal and its byte budget.
A rank is one expert worker with a dedicated stream. Give each rank
a different ordinal for multi-GPU execution. Repeating an ordinal
creates independent workers on one GPU for tests. Their budgets add up
on that physical GPU. The rank count cannot exceed the smallest layer's
expert count.

The primary reads the top-k IDs to build a permutation on the host.
A CUDA kernel gathers packed Q8_1 activations in rank order. Device
copies send the selected inputs to each worker. The workers execute
Gate, Up, SwiGLU and Down before returning Float32 rows. The primary
restores the original selection order before weighted reduction. The
CUDA driver determines the physical transport for cross-device copies.
Each layer waits for all selected workers.

`expert_stats()` returns one entry per rank. Workspace covers persistent
expert buffers sized for worst-case routing. The primary also budgets
for ordinary batch scratch, page tables and the KV pool. The counters
exclude allocator overhead, initial uploads and transfers outside expert
dispatch. See the [validation results](../benchmarks/granite/README.md#expert-parallelism).

### Device budgets for expert batches

Use `budgeted_expert_batch` to enforce one byte limit per visible CUDA
ordinal across ranks and batches. The existing `expert_parallel_batch`
continues to interpret limits per rank.

```rust,ignore
let pool = tensor_engine_runtime::DeviceBudgets::new(&[
    (0, 2usize << 30), (1, 1usize << 30),
])?;
let primary = tensor_engine_cuda::Device::with_ordinal(0)?;
let mut batch = model.budgeted_expert_batch(&primary, &pool, &[1], 4, 64, 64)?;
let id = batch.submit(&prompt, 32, None)?;
batch.step()?;
batch.cancel(id);
drop(batch);
assert_eq!(pool.usage(1)?.reserved, 0);
```

All ranks reserve their weights and workspace together before upload.
The primary also reserves the largest packed iteration for the batch
lifetime. Each request reserves its maximum KV pages and address table
on admission. The page count limit still applies. An admission failure
leaves the request ID available for retry. Cancellation between steps
and normal completion free the request's pages and table. This mode
keeps no idle pages so another batch can spend the returned capacity.

A failed iteration drains submitted work and drops newly allocated
pages. Existing requests keep their reservations and committed prefixes
for retry. Cancel requests to release those reservations immediately.
Dropping the batch also releases its rank and scratch reservations.
See the [CUDA ownership checks](../benchmarks/granite/README.md#device-ownership-and-retry).

## Partitioned attention

On Linux with the CUDA feature, construct `PartitionedAttention` with an
`AttentionShape`, 1–32 ordered `KvShard` slices and shared `DeviceBudgets`.
Each shard uploads Float32 keys and values once to its CUDA ordinal.
Shards may have different lengths, including zero. Query heads must be
a multiple of KV heads. Supported head widths are 32, 64, 128 and 256.

Pass position-encoded queries and a byte mask to `run`. Keys must already
include positional encoding. The mask covers all KV tokens in shard order
for each query row. Zero hides a token across all heads. A fully masked
row produces zeros. Each shard returns a local maximum, shifted weight
sum and unnormalized weighted values. The first rank rescales these
records to a common maximum and normalizes once. KV stays on its owner.

`run_cancellable` drains submitted work before returning cancellation.
Retry with the same resident cache or drop the plan to release it.
This standalone operator takes a fixed KV snapshot. Granite generation
continues to use its existing cache. See the
[comparison and example](../benchmarks/granite/README.md#partitioned-attention).

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)
