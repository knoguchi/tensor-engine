# Sparse Float32 products

Multiply a sparse M × K matrix by a dense K × N matrix. The direct Rust
API keeps the dense right operand and result on the device. COO inputs
are converted to canonical CSR once on the host. No dense copy of the
sparse operand is needed for execution.

## RTX 4070 Ti SUPER

On black (P-core 8), every result checked against the CPU sparse reference
matched exactly, including all cuBLAS SGEMM results. Entries are multiples
of 1/8 with small enough sums for exact Float32 arithmetic. This test does
not imply bitwise equivalence for arbitrary inputs. Structural zeros skip
multiplication, including when the corresponding right operand is NaN.

Median dense time divided by median CSR time, grouped by nonzero fraction.
Above 1 means CSR finished sooner.

| M × K × N | 0.1% | 1% | 10% | 50% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 127 × 257 × 17 | 1.74 | 1.82 | 1.40 | 0.54 | 0.28 |
| 512 × 512 × 64 | 2.50 | 2.23 | 1.11 | 0.37 | 0.18 |
| 1024 × 1024 × 128 | 3.57 | 2.43 | 0.67 | 0.18 | 0.08 |
| 2048 × 256 × 32 | 2.12 | 1.99 | 1.41 | 0.73 | 0.26 |

For 1024 × 1024 × 128 at 1%, dense took 22.92 µs and CSR took 9.45 µs.
Peak live allocations fell from 5.00 to 1.08 MiB. Converting unsorted
COO to CSR took another 62.62 µs once, and uploading the left operand
took 13.93 µs for CSR versus 267.69 µs for dense. At 10%, CSR used
1.80 MiB but took 34.06 µs versus 22.89 µs for dense. At 50%, the
column indices and values alone occupy the same space as the dense
left matrix, before adding row offsets. Select the representation
explicitly based on the shape, sparsity pattern and expected reuse.

## Reproduce

Run from the repository root on black or the M4 Pro with cached dependencies.

```sh
bash benchmarks/stress/sparse-products/run.sh
```

The [test](../../../tensor-engine/tests/sparse_products.rs) alternates the
order of the two methods over four rounds. Two use CSR directly and two
use reverse-order COO converted to the same CSR. Each round warms up three
times, times nine allocations and products individually through device
completion, then downloads and checks the final output. Uploads, CPU
preparation and readbacks are outside the product timer. The stored
upload time is repeated across samples in a round. Preparation times
are medians of three host measurements. Density is in parts per thousand.

Results go to `target/sparse260/{cuda,metal}`. See [CUDA](cuda/comparison.csv)
and [Metal](metal/comparison.csv) for nanoseconds and bytes. Adjacent
`trials.csv` and `preparation.csv` contain raw execution samples and
input statistics. Run `python3 benchmarks/stress/sparse-products/report.py
benchmarks/stress/sparse-products/cuda` to rebuild the CUDA table.

Logical peak counts one left operand, one right operand and one output.
A separate Nsight Systems run on CUDA tracked live stream allocations
through each readback. [Measured peaks](cuda/allocations.csv) matched
the logical sizes in all 40 cases. These exclude device initialization,
driver and pool reserves, library workspaces outside the traced stream
allocations and host data. Metal reports logical sizes only.
