# Transpose and Float32 matrix products

The [shared matcher](../../../tensor-engine-runtime/src/expression.rs)
recognizes a swap of the final two axes of either operand. The GPU reads
the original buffers. Exposing a transpose as an output preserves it.
Other consumers can still require materialization.

## CUDA on black

RTX 4070 Ti SUPER, P-core logical CPU 8. The [full sweep](cuda.csv)
covers 1, 8 and 64 logical rows, with one left matrix per row and one
shared right matrix. L and R identify the operands transposed in the
graph. Dimensions are logical M × K × N.

| Rows | Shape | Layout | Separate → fused µs | Launches | Peak allocated bytes |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | 64 × 64 × 64 | LR | 19.664 → 11.888 | 3 → 1 | 81,920 → 49,152 |
| 8 | 33 × 65 × 61 | LR | 19.169 → 14.309 | 3 → 1 | 233,416 → 148,916 |
| 64 | 256 × 256 × 256 | L | 179.399 → 98.205 | 2 → 1 | 50,593,792 → 33,816,576 |
| 64 | 256 × 256 × 256 | R | 105.995 → 108.412 | 2 → 1 | 34,078,720 → 33,816,576 |
| 64 | 256 × 256 × 256 | LR | 686.629 → 101.765 | 3 → 1 | 50,855,936 → 33,816,576 |

26 of 27 cases were faster. Median paired time reduction was 18.61%.
The largest reduction was 85.18%. The only slowdown was 2.28% for the
64-row right-only case above. Nsight shows a different cuBLAS tile for
that product. The shared transpose there saves just 256 KiB.

A transposed left operand prevents concatenating logical rows into one
tall matrix. In the initial BLAS-only experiment, eight 33 × 65 × 61
left-transposed products took 14.802 µs versus 11.258 µs separately.
For batches of single-tile outputs the fused kernel now transposes
panels while loading shared memory. This case took 13.483 µs versus
14.556 µs in the final sweep. Compare variants within the same sweep.

All outputs met a maximum absolute error bound of 1e-5 times the larger
of one and the maximum reference magnitude. The worst absolute difference
was 2.87e-6 or less between GPU paths and 1.72e-5 or less against CPU.
The [tests](../../../tensor-engine/tests/transpose_fusion.rs) also cover
broadcast in opposite directions, shared inputs, exposed transposes
and partial tiles spanning multiple blocks. PantheonSim MI300X and
RX 6900 XT exercised HIP with rocBLAS disabled. Physical AMD and the
rocBLAS dispatch remain unverified.

## Measurement

One placement check and three warmups precede eleven timed submissions
per variant. Wall time is the median through completion without profiling.
Both inputs stay resident. Verification downloads follow the timed calls.
A second run under Nsight Systems checks the actual kernel sequence for
all 15 submissions. Each fused submission launched one kernel.

- `peak_allocated_bytes` tracks CUDA stream allocations and frees, including
  retained input buffers and the result. It excludes device initialization,
  driver pool reserves and unrelated process memory. The measured peak
  matched the sum of live buffers in all 54 runs. Savings ranged from
  0.77% to 42.93% with a median of 32%.
- `peak_device_bytes` is TE's logical working set. It stops charging an
  input after its last read even when the caller keeps its handle.
  This peak fell in seven cases and was unchanged in twenty.

## Reproduce

Use the release test executable printed by Cargo as `bin`. Use a fresh
output directory for each trace. Set `nsys` to the Nsight Systems binary.

```sh
cargo test --release --locked -p tensor-engine --features cuda --test transpose_fusion --no-run
pin=benchmarks/performance/on-black
"$pin" "$bin" --ignored --skip measure --test-threads=1
"$pin" "$bin" --ignored --exact measure --nocapture > timing.log
"$pin" "$nsys" profile -t cuda --sample=none --cpuctxsw=none --cuda-memory-usage=true --export=sqlite -o tiled "$bin" --ignored --exact measure --nocapture
python3 benchmarks/performance/transpose-fusion/report.py timing.log tiled.sqlite > cuda.csv
```
