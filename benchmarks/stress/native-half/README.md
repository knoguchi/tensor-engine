# Resident 16-bit arithmetic

Run `bash benchmarks/stress/native-half/run.sh` from the repository root
on the M4 Pro or black with cached dependencies. The [test](../../../tensor-engine/tests/native_half.rs)
uses two resident inputs and a fresh resident output. It rotates mode
order over three rounds and records nine samples per mode per round
after three warmups. Times include output allocation, enqueue and device
completion. They exclude compilation, upload, readback and the CPU check.
The Float32 subtraction baseline adds a pre-negated right operand.

## Results

Medians in microseconds for 1,048,576 elements and one rectangular
product (M × K × N). Each row includes the time for the Float32 reference.
The two rightmost columns keep only the accumulator in Float32.

| Device | Operation | Float32 | Float16 | BFloat16 | Float16, wide sum | BFloat16, wide sum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 Ti SUPER | Add | 11.15 | 8.31 | 8.33 | — | — |
| RTX 4070 Ti SUPER | Sub | 11.14 | 8.36 | 8.35 | — | — |
| RTX 4070 Ti SUPER | Mul | 11.18 | 8.36 | 8.37 | — | — |
| RTX 4070 Ti SUPER | 256 × 512 × 128 | 14.71 | 23.38 | 23.36 | 23.04 | 23.54 |
| Apple M4 Pro | Add | 346.00 | 221.38 | 220.92 | — | — |
| Apple M4 Pro | Sub | 332.29 | 225.83 | 234.67 | — | — |
| Apple M4 Pro | Mul | 222.50 | 168.29 | 175.13 | — | — |
| Apple M4 Pro | 256 × 512 × 128 | 265.58 | 1351.29 | 1210.50 | 1298.79 | 323.50 |

The Float32 matrix baselines use cuBLAS or MPS. The explicit kernels
round each product before accumulating in K order, which limits
parallelism within a dot product. The largest product was slower in
both 16-bit formats. Smaller products behave differently. At 128³,
CUDA Float16 took 8.08 µs against 9.78 µs for Float32. Metal took
266.54 µs against 193.83 µs. Metal timing varied substantially, with
round medians of 266, 200 and 656 µs for the largest MPS product.
Avoid using these ratios as fixed dispatch thresholds.

## Arithmetic checks

The 42 cases per device matched the corresponding CPU arithmetic.
The inputs are exactly representable in both 16-bit formats, so the
error against Float32 measures arithmetic and output rounding without
input conversion error. For 256 × 512 × 128 the maximum absolute error
fell from 0.173889 to 0.009399 for Float16 and from 1.123596 to 0.068237
for BFloat16 when switching to a Float32 sum. A wide sum cannot restore
lost product bits. The existing graph storage path instead multiplies
in Float32 and produces a Float32 output.

Both backends passed ties to even, positive and negative overflow,
and cancellation probes. In the separate device tests the smallest
BFloat16 subnormal times one survived on CUDA but became zero on M4 Pro
Metal. The minimum normal BFloat16 times one half also became zero on
Metal. Float16 subnormals survived on both devices.

## Placement and memory

The [CUDA trace](cuda/kernels.csv) verifies the kernel names for each
case. The process ran on P-core 8. The half PTX uses rounded f16
operations and bf16 FMA instructions with constants for separate
multiply and add. Metal checks the dispatch or MPS counter per call.
All measured products ran on the requested GPU.

Peak live buffer bytes were measured in a separate run. CUDA counts
stream allocation events from Nsight Systems and includes word padding.
Metal uses the graph pool high-water mark on a fresh device per case.
The counts exclude context setup, pool reserves and library-private
memory outside these counters. The largest product went from 896 to
448 KiB on both GPUs. The largest elementwise operations went from
12 to 6 MiB. Float32 accumulation needs no extra output buffer.

See [CUDA](cuda/comparison.csv) and [Metal](metal/comparison.csv) for
all shapes, nanoseconds, maximum absolute error, RMSE and peak bytes.
The adjacent CSV files retain individual samples, edge checks and peak
measurements. Run `python3 benchmarks/stress/native-half/report.py
benchmarks/stress/native-half/cuda` to rebuild the CUDA summary from
saved data. Use the metal directory for Metal.
