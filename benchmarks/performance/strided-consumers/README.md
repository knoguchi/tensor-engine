# Extend views to strided consumers

The [resident benchmark](../../../tensor-engine/tests/strided_consumers.rs)
compares the ordinary materializing plan with expression selection on
the same device and resident inputs. Each test has just one arithmetic
operation. Existing multi-operation and matrix fusions keep priority.

The [full measurements](results.csv) cover 1, 8 and 64 logical rows with
Float32 input shape [3, M, N+3] for (M, N) equal to (17, 35) and
(128, 256). The cases are a permutation [2, 0, 1] followed by absolute
value, a last-axis slice starting at 2 of length N followed by bias
addition, and that slice followed by permutation [1, 0, 2] and bias
addition. The bias is shared across all rows.

## Results for 64 rows, M = 128 and N = 256

Median time in microseconds. Writes count only intermediate view outputs.

| Device | Case | Materialized | Strided | Dispatches | Writes eliminated |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 Pro | Permute | 594.000 | 566.292 | 2 → 1 | 24.28 MiB |
| M4 Pro | Slice | 690.542 | 463.916 | 2 → 1 | 24 MiB |
| M4 Pro | Chain | 1195.334 | 714.792 | 3 → 1 | 48 MiB |
| RTX 4070 Ti SUPER | Permute | 197.313 | 129.147 | 2 → 1 | 24.28 MiB |
| RTX 4070 Ti SUPER | Slice | 145.032 | 59.934 | 2 → 1 | 24 MiB |
| RTX 4070 Ti SUPER | Chain | 670.057 | 67.121 | 3 → 1 | 48 MiB |

Across 18 cases per device, median per-case time savings were 12.7%
on Metal and 26.9% on CUDA. Small differences may reflect timing noise.
Every output matched the CPU reference exactly. Both paths recorded zero
host payload transfers during execution. The session peak was unchanged
in every pair. For example, the chain above needs 50,627,584 bytes at
peak in both modes because the input and a full result coexist.

The profile counts one dispatch per executed map in these graphs. Copy
bytes are derived from materialized Slice and Transpose descriptors and
row counts. They exclude reads, final results and hardware cache traffic.
Additional checks cover two strided operands, broadcasting a singleton
slice of the same input, a branch with a dense reduction reader, and a view returned as a graph output.

## Reproduce

```sh
cargo test --release --locked -p tensor-engine --features metal --test strided_consumers -- --ignored --nocapture --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test strided_consumers -- --ignored --nocapture --test-threads=1
```

CUDA ran on black pinned to P-core CPU 8. Five rounds alternate which
mode runs first. Each mode in each round runs one profiled call, three
warm-ups and eleven timed submissions through completion. The median
uses all 55 timed calls per mode. Initial upload and verification are
outside the timer. The session peak excludes driver and host allocations.
