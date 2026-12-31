# Metal and CUDA expert split

PR #149 builds on #148. It checks dispatch across two machines
using an Apple M4 Pro and black's RTX 4070 Ti SUPER. The Metal example
expects the dimensions of the Granite 3.1 1B A400M Instruct Q8 export.
Use matching source trees on both hosts. On Linux, follow the
[Q8 export instructions](../../README.md#paged-kv-cache) to populate
`model/` and build the coordinator from the workspace root.

```sh
cargo build --release --locked -p tensor-engine-llm --features cuda --example hybrid
```

From the Mac, replace the working directory in the remote command.
SSH carries the binary protocol on stdin and stdout. Diagnostic messages
use stderr. Only connect to a trusted coordinator.

```sh
cargo run --release --locked -p tensor-engine-metal --example hybrid_worker -- black \
  'cd /path/to/tensor-engine && LD_LIBRARY_PATH=/usr/local/cuda/lib64 target/release/examples/hybrid'
```

The control runs entirely on CUDA. The second run keeps attention, KV,
routing and aggregation on black. Each layer assigns experts 0–15 to
CUDA and streams the upper 16 experts' Q8 weights once to the Mac.
Metal multiplies Gate, Up and Down. The Mac CPU handles unpacking,
SwiGLU and intermediate quantization. Each job sends packed Q8_1 inputs
and local IDs, then returns Float32 Down outputs in route order.

The [recorded run](m4-black.txt) used three staggered requests with
two slots and 288 exchanges across 24 layers. The split run computed 10,778 routes on
CUDA and 10,982 on Metal. All request IDs and finish flags matched.
One of 20 greedy predictions differed.
For request ID 1, CUDA returned token 42665 and the split returned 438. Matching CUDA's half-scale
rounding before Down did not remove that difference.

After the split batch was dropped, the coordinator replayed every Metal
job on CUDA using its original layer, input, selected experts and
single-row or grouped kernel. Relative L2 over the concatenated outputs
was 1.14e-6. The largest per-route relative L2 was 1.095e-3. This
checks the worker independently of later changes in the generated
prefix. Exact token equivalence remains unresolved.

The single-run coordinator times were 37.7 ms for CUDA and 5.35 s for
the split, including synchronous exchanges and recording for replay.
The Mac recorded 14.81 s end to end including SSH startup, the control,
612 MiB of weights, inference and replay. The worker received 12,698,648
job bytes and sent 44,982,272 result bytes before SSH framing. These
measurements do not characterize CUDA peer copies or multi-GPU scaling.
