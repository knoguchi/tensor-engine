# Reducing Float32 views on device

The [test](../../../tensor-engine/tests/strided_reductions.rs) compares a
materialized Slice or Transpose path with direct reads of the owner, in
the same release binary. On MX250 both the materialized control and
direct reduction are new. This comparison measures the cost of making
a dense copy on Pascal, not a speedup over a previously shipped GPU path.

| Device | Faster cases of 18 | Median speedup | Nested slice, transpose, slice and sum, 8 rows, 128 × 257 (µs) |
| --- | ---: | ---: | ---: |
| M4 Pro Metal | 14 | 1.11× | 223.42 → 170.54 |
| RTX 4070 Ti SUPER CUDA (black, P-core 8) | 18 | 1.81× | 23.17 → 10.09 |
| MX250 Pascal (vostro) | 18 | 3.52× | 382.45 → 39.62 |

Each speedup divides the median materialized time by the median direct
time. The table reports the median of these ratios across six graphs
and three shapes. The three additional returned-view controls per device
keep the copy in both modes. On Metal the smallest branch took 209.00 →
226.33 µs (+8.29%). At 3 rows, 33 × 65, nested min, sum and the branch
slowed by 0.97%, 3.54% and 0.07%. These are observed differences from
one run. The test does not establish significance.

In the example column, intermediate tensors fell from three to zero,
removing 3,190,912 bytes of materialized results. Peak tensor bytes
reported by the session fell from 2,150,720 to 1,089,824 on each device.
This excludes driver overhead. No host transfers occurred inside either
resident execution. The logical input upload (1,081,600 bytes) and result
download (8,224 bytes) were unchanged. Materialized bytes count output
sizes, not measured DRAM traffic.

## Coverage and timing

Use an owner of shape [m + 2, n + 3] per logical row. Test (rows, m, n)
of (1, 7, 13), (3, 33, 65) and (8, 128, 257). Cases include a slice sum,
transpose maximum, nested minimum, product and sum, and two reductions
on different axes of the same view. A seventh case returns the view and
its maximum. The profiler counts intermediate Slice and Transpose
outputs, excluding graph outputs. Direct cases require the
StridedReduction dispatch, no CPU fallback and zero intermediate copies.

Each mode runs one profiled invocation, two warmups and seven timed calls
per round. Alternate mode order over three rounds. Time the synchronous
resident call, excluding input setup, profiling, downloads and CPU
validation. Check the last result of each round and mode against the CPU,
including secondary outputs and output order. Separately download and
check the original owner. CSV up and down columns count one logical
input and result, excluding the validation read. All checked values were
exact for the chosen multiples of 1/64 and products of ±1. General sums
can round differently. Pascal uses Float32 addition and the full CUDA
path accumulates sums in Float64.

## Reproduce

Run from the workspace root. On black build the CUDA test with
`--no-run`, run the resulting executable through
`benchmarks/performance/on-black` and copy only the executable to vostro.
Use the same test arguments on both hosts.

```sh
cargo test --release --locked -p tensor-engine --features metal --test strided_reductions -- measure_strides --ignored --nocapture --test-threads=1
cargo test --release --locked -p tensor-engine --features cuda --test strided_reductions --no-run
python3 benchmarks/performance/strided-reductions/report.py mac.log black.log vostro.log
```

Use Python 3.10 or later. With no arguments the script regenerates
[comparison.csv](comparison.csv) from the 2,646 saved [samples](trials.csv).
