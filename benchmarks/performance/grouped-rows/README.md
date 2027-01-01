# Group rows by device-resident indices

The [test](../../../tensor-engine/tests/grouped_rows.rs) selects two of
eight Float32 matrices per row. At least half the choices select matrix
zero, some IDs repeat within a row and the last matrix is unused.
[Results](results.csv) include both a shared vector per row and separate
vectors per choice. Times below are median microseconds for shared vectors.

| Device | Rows | K × N | Host grouping | Direct GPU | Automatic grouping |
| --- | ---: | ---: | ---: | ---: | ---: |
| M4 Pro | 5 | 13 × 35 | 539.542 | 432.125 | 438.250 |
| M4 Pro | 32 | 1024 × 512 | 624.292 | 550.042 | 264.375 |
| M4 Pro | 128 | 256 × 1024 | 714.125 | 1017.708 | 310.500 |
| RTX 4070 Ti SUPER | 5 | 13 × 35 | 72.474 | 13.281 | 13.019 |
| RTX 4070 Ti SUPER | 32 | 1024 × 512 | 157.272 | 59.647 | 46.262 |
| RTX 4070 Ti SUPER | 128 | 256 × 1024 | 137.971 | 101.964 | 67.094 |

Host grouping reads IDs back, builds per-matrix row lists on the CPU and
uploads those lists and the inverse permutation for GPU execution.
This reconstructs the prior host workflow for Metal. Direct GPU executes
one product per choice, the existing CUDA path and an additional Metal
control. Both GPU modes avoid the host path's 120, 768 or 3072 bytes
of index traffic. Automatic grouping used one grouped dispatch per timed
product. At five rows, grouping took 1.4–1.5% longer than the Metal
direct control. The larger products improved on both controls.

The [initial CUDA port](cuda-initial.csv) of the generic code from #218
serialized popular matrices within each window. At 32 rows that took
86.502 µs against 59.065 µs direct. Electing a block leader for every
four matches in a 32-choice window allows parallel work on the same matrix.
No model-specific changes are included.

## Reproduce

Run on the M4 Pro and on black respectively.

```sh
cargo test --release --locked -p tensor-engine --features metal --test grouped_rows -- --ignored --nocapture --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test grouped_rows -- --ignored --nocapture --test-threads=1
```

The CUDA process ran on P-core CPU 8. The test rotates the three modes
and measures runs 4 through 14 on resident inputs. Timing includes graph
construction, resolution, execution and completion. Initial uploads and
final verification are outside the timer. Transfer counts track tensor
payloads and exclude device status checks. Peak bytes track session
resources, excluding driver allocations and host scratch. The two GPU
modes have identical tracked peaks for each shape.

Maximum absolute error against the scalar reference was below 0.000007
on both GPUs. Separate tests cover window boundaries, invalid IDs and
retry, and changing TopK indices shared by two consecutive products.
