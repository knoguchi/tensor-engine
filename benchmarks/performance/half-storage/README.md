# Float16 and BFloat16 storage

The [hardware test](../../../tensor-engine/tests/half_storage.rs) compares
a batch of M row vectors of length K with a shared K × N weight matrix.
Both inputs use the indicated storage. All products accumulate and return
Float32. See [results](results.csv) and [individual trial medians](trials.csv).

## Time and memory

Median microseconds per synchronous graph call on independent deterministic
pseudorandom inputs. Peak bytes are the session's logical GPU allocations.
The two 16-bit formats have identical storage costs on both devices.

| M × K × N | Metal F32 | F16 | BF16 | CUDA F32 | F16 | BF16 | Peak bytes F32 → 16-bit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 513 × 257 | 422.8 | 184.2 | 142.7 | 52.1 | 36.6 | 36.7 | 530444 → 265736 |
| 17 × 127 × 65 | 162.6 | 149.6 | 143.1 | 23.6 | 21.5 | 21.6 | 46076 → 25248 |
| 64 × 512 × 256 | 181.5 | 292.7 | 209.7 | 76.2 | 57.3 | 56.6 | 720896 → 393216 |
| 256 × 512 × 512 | 217.4 | 331.6 | 227.3 | 201.0 | 134.0 | 134.1 | 2097152 → 1310720 |

CUDA used cuBLAS GemmEx for the homogeneous half products on the RTX
4070 Ti SUPER. Elapsed time fell 8.3–33.4%. Metal on M4 Pro was faster
at 1 and 17 rows and slower at 64 and 256 rows. At 64 rows Float16
took 61.2% longer and BFloat16 took 15.5% longer. Timing varied across
Metal trials. The first case also runs first in each process, so the
one-row speedups should be interpreted cautiously.

Upload bytes fell by half in every case. Output bytes stayed at 4 × M × N.
For 256 rows, uploads fell from 1.5 MiB to 0.75 MiB and downloads stayed
at 0.5 MiB. Total payload and peak bytes both fell 37.5%. These are
logical transfers on Metal's unified memory. Counters exclude driver
memory, library workspaces, CPU input packing and reference outputs.

## Precision and execution

The test checks GPU placement and compares each result with CPU execution
on the same stored values. Maximum absolute differences for the two
16-bit formats stayed below 0.000014. It separately measures the change
from each GPU's original Float32 result using the L2 norm of the difference
divided by the L2 norm of the reference. Across the four random cases,
that relative error was at most 0.027% for Float16 and 0.21% for BFloat16.
A second 256 × 512 × 512 case uses the same periodic sequence in both
operands. Cancellation increased the relative errors to 0.050% and
2.56% respectively. Repeating the calculation on the CPU with the
rounded inputs reproduces the discrepancy.

All 65,536 words of each encoding expanded bit-for-bit on CPU, Metal
and CUDA, including NaNs, infinities, subnormals and signed zeros.
The tests also cover all six mixed input pairings. On CPU and both GPUs,
the dot product of [4096, 1, -4096] and [1, 1, 1] retained the unit term.
Products with infinities of opposite signs or a NaN produced NaN. Mixed products and
unsupported cuBLAS layouts use a CUDA tile kernel. Metal uses SIMD
fragments and a parallel dot product for narrow shapes. The CPU uses
a portable widening kernel. Dense intermediates are unnecessary.

## Reproduce

```sh
cargo test --release --locked -p tensor-engine --features metal --test half_storage -- --ignored --nocapture --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test half_storage -- --ignored --nocapture --test-threads=1
```

Each process runs one placement check, three warm-ups and 21 timed calls
per case. Metal reports the median of three process medians. CUDA ran
one process pinned to P-core CPU 8 on black. Input buffers are prepacked.
Each timed call includes upload of both inputs, computation and readback.
No persistent weight cache or CPU work sharing was enabled.
