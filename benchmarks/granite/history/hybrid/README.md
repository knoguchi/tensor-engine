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
prefix. The [operation trace](#first-divergence) explains the mismatch.

The single-run coordinator times were 37.7 ms for CUDA and 5.35 s for
the split, including synchronous exchanges and recording for replay.
The Mac recorded 14.81 s end to end including SSH startup, the control,
612 MiB of weights, inference and replay. The worker received 12,698,648
job bytes and sent 44,982,272 result bytes before SSH framing. These
measurements do not characterize CUDA peer copies or multi-GPU scaling.

## First divergence

PR #162 reproduced the original 19/20 match on the M4 Pro and black.
Request 1 first disagrees at its fourth generated token, batch iteration
6. All indices below are zero-based. A job is one layer of one iteration,
numbered as `24 * iteration + layer`. The model uses ordered Down sums.

The first numerical difference occurs in **layer 0 Gate and Up products**.
CUDA computes the two projections together. The trace reconstructs each
pre-SwiGLU accumulator with the same grouped MMQ loop and a plain output
epilogue. In route and column order the first Gate difference is expert 31,
column 2, job 0. Request 1 starts at job 48. Its first Gate difference is
expert 17, column 1, −7.2997341156 versus −7.2997345924.

For both jobs the selected IDs, routing weights and packed inputs match.
The bytes received on the Mac match the selected input rows on black.
After SwiGLU and requantization, the effective inputs to Down agree across
all 66 and 247 remote routes respectively. The Gate and Up differences
therefore disappear at that boundary. **Down introduces a fresh difference**
that reaches the residual stream.

### Rounding mechanism

For each block of 32 values let `d` be the integer dot product, `a` the
activation scale and `w` the weight scale. Both paths accumulate in
Float32. The multiplication inside the FMA argument rounds first.

| Kernel | Accumulation |
| --- | --- |
| [CUDA grouped MMQ](../../../../tensor-engine-cuda/kernels/grouped_mmq.cuh) | `fma(float(d), a * w, sum)` |
| [Metal Q8 products](../../../../tensor-engine-metal/kernels/bytes.metal) | `fma(float(d) * w, a, sum)` |

The [scalar calculation](analyze.py) uses the actual Q8 codes, binary16
scales and Linux libm `fmaf`. It reproduces both devices' results exactly
for the [reported elements](diagnosis.txt). In particular, for request 1,
prompt offset 47 (packed row 48), expert 22, Down column 965, the
[16 partial sums](blocks.csv) first differ at block 11. The dot is −18,377,
the activation scale is 0.082275390625 and the weight scale is
0.00013363361358642578.

### Causal check

On black, execute the original schedule entirely on CUDA through the
disagreement. Before residual accumulation replace only the specified
remote Down outputs with their recorded Metal values. Check the packed
inputs and route IDs byte for byte before each substitution. Each trial
uses fresh requests. The [272 trials](cases.csv) use half-open job ranges
and half-open flat element ranges within the route-major Down array.

1. Sweep all 169 prefix lengths through job 167. Prefixes through length
   48 select 42665. Including job 48 switches to 438. Later prefixes
   switch back and forth, so the experiment checks every boundary.
2. Replace only the remote rows of request 1 at job 48, then each prompt
   row separately. Only packed row 48 flips the token on its own.
3. Split that row's output range, testing both halves of every range that
   flips the token. Elements 394149 and 394181 each suffice independently.
   This search does not exclude other combinations.

Element 394181 is route 384, expert 22, column 965. Replacing
0.5881554484367371 (`0x3f16915b`) with 0.5881555080413818
(`0x3f16915c`) changes exactly one Float32 value by one ULP. The
corresponding layer-zero residual changes in just that coordinate.
Six routing weights change at layer 1. At layer 4 the FFN Q8_1 scale
for block 19 changes from 0.0297088623 to 0.0297241211. At layer 11
the first changed expert set at packed row 52 substitutes expert 30 for
16. This is the isolated one-element trajectory. The full split introduces
many differences simultaneously.

| Execution | Raw score 42665 | Raw score 438 | Difference |
| --- | ---: | ---: | ---: |
| CUDA | 144.95786 | 143.65211 | +1.30574 |
| CUDA with element 394181 replaced | 142.31203 | 144.49810 | −2.18607 |
| Original split | 143.48178 | 144.02165 | −0.53987 |

These are the pre-argmax scores for request 1. The substitution establishes
sufficiency, not a unique cause. The diagnostic leaves inference arithmetic
unchanged and makes no guarantee of identical generations across devices.

### Reproduce the trace

Use fresh private trace directories and the same model as #149. Keep
the raw activations local. On black, from the checkout with the Q8 export,
build the optional diagnostic coordinator.

```sh
cargo build --locked --release -p tensor-engine-llm --features hybrid-trace --example hybrid
```

From the Mac, set the remote checkout path and run the Metal worker.

```sh
remote=/path/to/tensor-engine
TE_TRACE=target/m4 cargo run --locked --release -p tensor-engine-metal --example hybrid_worker -- black \
  "cd $remote && TE_TRACE=trace LD_LIBRARY_PATH=/usr/local/cuda/lib64 target/release/examples/hybrid"
scp target/m4/*.metal target/m4/*.wire "black:$remote/trace/"
```

On black, replay the trusted recordings. The analyzer requires NumPy and
checks this specific model, shape, schedule and observed divergence.

```sh
TE_SWEEP=trace/split LD_LIBRARY_PATH=/usr/local/cuda/lib64 target/release/examples/hybrid > cases.csv
python3 benchmarks/granite/history/hybrid/analyze.py > diagnosis.txt
```
