# Shared-input products on CUDA

Measured on black, RTX 4070 Ti SUPER, logical P-core 8. The timed path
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

Combine the sample rows under one header with a leading run index (1–5).
Run `python3 -B benchmarks/performance/shared-input-products/compare.py`.
