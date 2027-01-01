# Shared-input products on CUDA

Initial byte-only selection measured on black, RTX 4070 Ti SUPER, logical P-core 8. The timed path
starts at resident submission and ends after completion. Graph building,
initial uploads and output checks stay outside the timer. Each process
alternated the order of independent products (zero batch workspace) and
automatic selection (64 MiB workspace). Five processes each discarded
four pairs and recorded 50 pairs per case. Both variants used the same
pipeline with separate cached plans. Output widths were 2, 5 and 3.

[Summary](summary.csv) shows median times and the median percentage change
over 250 pairs per case. Negative values mean shorter elapsed time.
[Samples](cuda.csv) include peak device bytes reported by the pipeline.
All cases replaced three products with one, matched CPU outputs at the
first and final iterations and recorded no host transfers within submission.

Adjacent slices saved 32.85–39.61% with zero packing. Separate weights on
the right at K=128 and 256 positions took 17.81% longer (19.74 to 23.26 µs)
and raised peak bytes from 144,896 to 146,432. The larger case improved
13.93%. The byte estimate chose batching even in the slower case. Check
the additional column concatenations and result slices before enabling
this path by default. Timing alone cannot attribute the regression to
a particular kernel.

Run five times with the CUDA toolkit on PATH.

```sh
benchmarks/performance/on-black cargo test --locked --release -p tensor-engine \
  --features cuda --test shared_input_products compare_shared_products -- --ignored --nocapture
```

For the original code at 00a19ea, combine the sample rows under one header with a leading run index (1–5).
Run `python3 -B benchmarks/performance/shared-input-products/compare.py`.

## Dispatch-aware selection

[New samples](auto.csv) and [summary](auto-summary.csv) use the same five
processes and 250 pairs per case. The batched column now means automatic
selection. Check products_saved to see which plan actually ran. Compare
paired changes within each run because host load differed. CPU 8 had
background activity before profiling. The previous +17.81% case kept
three independent products, with 22.433 µs independent and 22.385 µs
automatic (0.00% median paired change). Both peaked at 144,896 bytes.
The other seven cases retained one product and saved 3.38–42.62% against
their concurrent controls. Explicit result checks and zero transfer
assertions passed. No claim about whole-model throughput follows.

### What the trace showed

Nsight Systems on the original binary recorded the following median
GPU kernel sums in microseconds for separate right weights. The common
absolute-value branch adds one launch to both variants.

| K × positions | Plan | Launches | GEMM | Pack | Split |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 × 256 | Independent | 4 | 10.976 | 0 | 0 |
| 128 × 256 | Combined | 9 | 3.648 | 5.504 | 4.224 |
| 512 × 1024 | Independent | 4 | 24.960 | 0 | 0 |
| 512 × 1024 | Combined | 9 | 9.120 | 5.632 | 4.320 |

CUDA maps the two inputs of each binary concatenation separately.
Two concatenations cost four launches. Three column slices cost another
three. Removing two matrix products leaves five extra launches. Their
GPU work alone outweighs the smaller product savings. The trace does
not isolate host overhead from wall time.

### Calibration and reproduction

Run `python3 dispatch.py` here to regenerate [phase medians](profile.csv)
from the [kernel records](kernels.csv.gz). To replace them, run the
original test binary at 00a19ea under
`benchmarks/performance/on-black nsys profile --sample=none --cpuctxsw=none -t cuda --export=sqlite`
with test arguments `compare_shared_products --ignored --nocapture`.
Pass the SQLite path to dispatch.py. It groups launches by stream
synchronization and uses the known test order and branch layout.
For current measurements use the command above with auto.csv as output,
then run compare.py.

Warm adjacent strided maps within one submission start 2,272 ns apart
at the median. For each recorded [#81 matrix shape](../history/costs-pr81/trace.csv)
divide each input's bytes by median GPU kernel time. The median over
both orientations and all shapes is 25.496 bytes/ns. Multiplying gives
57,927 equivalent activation bytes per additional launch. This estimate
includes scheduling gaps and kernel service. It is a proxy for this
GPU, not a measured universal hardware constant. The planner charges
net extra dispatches in addition to estimated copy traffic and peak
growth. Callers can replace the estimate or use byte-only selection.
