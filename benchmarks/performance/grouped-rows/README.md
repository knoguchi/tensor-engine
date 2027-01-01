# Resident grouped products

[Results](results.csv) compare two ways to compute a Float32 product with
a bank of eight matrices, two choices per row, repeated selections, skew
and an empty group. Inputs, bank and IDs start on the GPU. Broadcast
reuses one input vector per row. Otherwise each choice has its own vector.

The host path downloads IDs, builds group lists, uploads row indices and
an inverse permutation, and applies a product per nonempty group. The
device path uses the same bank and selects matrices inside the product.
Time includes grouping, graph construction, resolution and execution to
completion. The median uses runs 4–14. Transfers count tensor payloads,
excluding initial setup, output verification and backend control traffic
such as the CUDA index error flag. The final result is compared element by
element with a CPU reference. Invalid IDs and successful retry are tested
separately.

| Machine | Rows | K × N | Broadcast host → device µs | Separate host → device µs | Routing payload bytes |
| --- | ---: | --- | ---: | ---: | ---: |
| M4 Pro | 5 | 13 × 35 | 265 → 144 | 227 → 133 | 120 → 0 |
| M4 Pro | 32 | 1024 × 512 | 698 → 389 | 726 → 208 | 768 → 0 |
| M4 Pro | 128 | 256 × 1024 | 840 → 706 | 834 → 268 | 3072 → 0 |
| RTX 4070 Ti SUPER | 5 | 13 × 35 | 118 → 17 | 117 → 17 | 120 → 0 |
| RTX 4070 Ti SUPER | 32 | 1024 × 512 | 199 → 96 | 197 → 97 | 768 → 0 |
| RTX 4070 Ti SUPER | 128 | 256 × 1024 | 195 → 81 | 197 → 80 | 3072 → 0 |

Run on the respective host from the workspace root.

```sh
cargo test --release --locked -p tensor-engine --features metal --test grouped_rows -- --ignored --nocapture
cargo test --release --locked -p tensor-engine --features cuda --test grouped_rows --no-run
# Set bin to the executable printed by cargo on black.
benchmarks/performance/on-black "$bin" --ignored --nocapture
```

## Qwen4 Wide

[Raw runs](../../qwen4/grouped-rows.csv) include a 512 MiB device budget,
32 or 128 prompt IDs followed by 16 forced tokens, ID i given by
(4 + 17i) mod 8191. Each process runs six times. Rates below use the
median durations of runs 2–6. Compare with the saved [#215 Metal
results](../../qwen4/metal-prefill.csv) and [llama.cpp Metal
results](../../qwen4/metal-vector.csv). This small two-layer synthetic
model fits in memory. Streaming still reads selectors to choose file ranges.

| Device and build | 32 prefill / decode tok/s | 128 prefill / decode tok/s |
| --- | ---: | ---: |
| Metal #215 | 4058 / 398 | 5269 / 383 |
| Metal #218 | 4835 / 424 | 6709 / 414 |
| llama.cpp Metal | 12254 / 872 | 30820 / 834 |
| CUDA #217 initial | 5401 / 479 | 6339 / 386 |
| CUDA #218 initial | 3603 / 287 | 3795 / 231 |
| CUDA #217 adjacent | 5565 / 493 | 7558 / 465 |
| CUDA #218 adjacent | 4997 / 396 | 7033 / 386 |

No matching CUDA baseline was present in the saved Metal data. Both
CUDA binaries ran on black pinned to P-core 8. The first measurements
(base and final) were separated by development work. The adjacent check
(compare-old then compare-new) also regressed. The reported NVIDIA
driver mismatch and large variation limit attribution. Do not infer a
cause from the grouped microbenchmark. Both GPUs matched all 204 saved
llama.cpp prediction IDs per sweep, covering 34 distinct positions.

For 128 tokens, six complete runs including decode reduced graph calls
from 2532 to 2304, device uploads from 339820376 to 314609592 bytes and
downloads from 6504 to 408 bytes, leaving only predicted IDs in the
download counter. The final device cache fell from 286802048 to
261603456 bytes. Counters are cumulative per process, repeated per row.
