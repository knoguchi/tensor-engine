# Multi-row stencil fusion

On black (RTX 4070 Ti SUPER, P-core 8), compare four independent
axis-zero gathers followed by a pointwise expression with one checked
stencil kernel. Both variants use the same release executable and resident
inputs with PTX specialization off. Only expression stencil folding changes.

| Rows | Grid per row | Maps | Median µs before → after | Speedup | CUDA pool used, peak MiB before → after |
| ---: | --- | --- | ---: | ---: | ---: |
| 2 | 15 × 17 | shared | 21.25 → 13.61 | 1.56× | 0.148 → 0.141 |
| 3 | 16 × 16 | shared | 21.05 → 13.27 | 1.59× | 0.154 → 0.143 |
| 5 | 17 × 257 | shared | 22.41 → 13.82 | 1.62× | 0.699 → 0.366 |
| 2 | 96 × 256 | shared | 25.48 → 15.13 | 1.68× | 1.633 → 0.883 |
| 4 | 96 × 256 | shared | 32.30 → 18.14 | 1.78× | 2.758 → 1.258 |
| 8 | 96 × 256 | shared | 46.27 → 24.17 | 1.91× | 5.008 → 2.008 |
| 16 | 96 × 256 | shared | 72.19 → 36.07 | 2.00× | 9.508 → 3.508 |
| 4 | 257 × 257 | per row | 54.83 → 28.57 | 1.92× | 10.211 → 6.180 |
| 4 | 511 × 513 | shared | 160.74 → 77.24 | 2.08× | 28.133 → 12.133 |
| 4 | 511 × 513 | per row | 713.27 → 76.55 | 9.32× | 40.133 → 24.133 |

All 20 [paired cases](comparison.csv) improved. The median of the
speedup ratios was 1.73×. Nsight Systems counted five launches before
and one after in every case. The four avoided Float32 grids account for
exactly `16 × rows × height × width` bytes less peak CUDA pool usage.

The largest per-row case is an outlier. Its four baseline round medians
were 712.7–713.6 µs. The separate trace shows 154.8 → 66.5 µs of summed
kernel time. The original path crossed the 32 MiB pool reservation
boundary, and the pool retained 64 MiB for the following fused run.
Kernel time alone does not explain the full wall-time gap. This test
does not isolate the cost of memory pool growth.

## Protocol

The [test](../../../tensor-engine/tests/multi_row_stencil.rs) uses a
five-point periodic stencil with shared neighbor maps or different
horizontal and vertical offsets per logical row. It checks the outer
edges of each grid, including grids whose rows cross CUDA block boundaries.
Each final result per round matched the CPU interpreter bit for bit.
A second readback confirmed that the original field was unchanged.
The [mixed-map test](../../../tensor-engine/tests/stencil_fusion.rs)
also exercises shared fields, out-of-range IDs inside a batch, UInt32
maximum and successful retry with both ordinary and generated PTX kernels.

Alternate execution order over four rounds. Each round includes a placement
probe, two warmups and nine timed calls per mode. The [1,440 samples](trials.csv)
exclude input uploads and validation readbacks. Resident execution required
no host transfers or CPU fallback. A separate Nsight process executes each
case once. Validation copies delimit the kernel and allocation events.

The CSV distinguishes the session's logical live tensor peak from the
maximum allocated bytes reported at CUDA pool allocation events. Logical
lifetimes can end before a resident input buffer is released. For per-row
maps, the logical peak barely changes even though the CUDA allocation
peak drops. Reserved pool capacity is reported separately. These figures
exclude memory outside this pool such as the driver context.

## Reproduce

Run from the workspace root on black with CUDA and Nsight Systems on PATH.

```sh
bash benchmarks/stress/multi-row-stencils/run.sh
python3 benchmarks/stress/multi-row-stencils/report.py target/stencil259
```

The script stores logs, CSVs, the Nsight report and the SQLite export
under `target/stencil259`. The second command regenerates both CSVs
without repeating the GPU runs.
