# Independent projections

One logical row, resident Float32 inputs and outputs, 512 MiB budget.
Each case runs the original graph and its shape-specialized rewrite.
The matrix is K × N. Vectors come from consecutive rows of one allocation
or separate allocations. CUDA enables PackRows in both modes. Wall time
covers DeviceSession submission through completion, excluding graph
construction, initial upload and verification readback. The median uses
21 calls after three warmups. Every pair checks every final output
element against the original in order with absolute error below 0.0001.
No host transfers occur inside the measured calls.

| 128 vectors, K=N=1024 | Original µs | Batched µs | Speedup | Peak live bytes before → after |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro Metal, contiguous | 3748.8 | 314.7 | 11.91× | 5242880 → 5242880 |
| M4 Pro Metal, separate | 3732.8 | 1073.5 | 3.48× | 4722688 → 5242880 |
| black CUDA, contiguous | 500.4 | 49.2 | 10.18× | 5242880 → 5242880 |
| black CUDA, separate | 588.6 | 98.9 | 5.95× | 4722688 → 5242880 |

Peak is the runtime's logical live device bytes. External allocations
remain owned by the caller even after their last graph use. Driver pools,
library scratch space and total process memory are outside this metric.
Metal reports TE dispatches and MPS product encodes separately. MPS
internal launches are opaque. For 128 separate inputs, packing adds 254
TE dispatches while reducing 128 MPS products to one. CUDA uses one
packing launch and one product. Contiguous inputs avoid packing on both.

## Reproduce from the workspace root

```sh
report=benchmarks/performance/auto-batch/report.py
cargo test --locked --release -p tensor-engine --features metal --test auto_batch -- --ignored --nocapture >metal.log
python3 "$report" metal.log >metal.csv

# On black, use the executable printed by cargo.
cargo test --locked --release -p tensor-engine --features cuda --test auto_batch --no-run
pin=benchmarks/performance/on-black
"$pin" "$bin" --ignored --nocapture >cuda.log
TE_BATCH_TRACE=1 "$pin" nsys profile -t cuda --export=sqlite -o trace "$bin" --ignored --nocapture
python3 "$report" cuda.log trace.sqlite >cuda.csv
```

The CUDA trace uses a separate single execution per graph on P-core 8.
The report counts GPU kernels between consecutive groups of output
downloads. See [CUDA](cuda.csv) and [Metal](metal.csv) for all cases.
