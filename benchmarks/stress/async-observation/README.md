# Asynchronous observation points

Run `bash benchmarks/stress/async-observation/run.sh` on the M4 Pro or
black from the workspace root. The CUDA run pins the process to P-core
8. Results go to `target/observe262/{metal,cuda}`. To reproduce the
summary with saved samples, run
`python3 benchmarks/stress/async-observation/report.py benchmarks/stress/async-observation/cuda`
or pass the metal directory.

## Workload

The [test](../../../tensor-engine/tests/async_observation.rs) keeps the
original Float32 X and W resident, produces Y = X + X and a contiguous
view of Y, then computes Y × W. The synchronous chain completes and
checks the view before it submits the product. The asynchronous chain
stages the view, submits the product and checks the observation before
returning the result. The input data makes the CPU reference exact.

Each trial includes submission, host validation of every observed byte
and completion of the whole request. Verifying the final product on the
CPU is outside the timer. The order alternates for four warmups and 20
measured pairs. Observation time includes staging, waiting and access to
host bytes, excluding the speculative submission and the comparison.
Drain time runs from the end of the request closure through publication.
These are wall times. Submissions may themselves block, so a shorter
observation wait alone does not establish a faster request.

## Results

Medians in µs, synchronous → asynchronous. See [CUDA](cuda/comparison.csv)
and [Metal](metal/comparison.csv) for the nine cases per backend.

| GPU | M × K × N | Observed | Total | Observation | Final drain | Peak in both modes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 Ti SUPER | 512 × 256 × 256 | 32 KiB | 31.54 → 23.31 | 12.10 → 3.31 | 7.94 → 5.07 | 1.75 MiB |
| RTX 4070 Ti SUPER | 1024 × 1024 × 256 | 4 B | 53.02 → 49.27 | 12.91 → 7.25 | 28.00 → 26.42 | 10 MiB |
| RTX 4070 Ti SUPER | 1024 × 1024 × 256 | 4 MiB | 822.21 → 620.22 | 383.91 → 331.62 | 28.01 → 2.88 | 10 MiB |
| M4 Pro | 512 × 256 × 256 | 32 KiB | 408.42 → 408.35 | 153.56 → 6.60 | 193.90 → 191.15 | 1.75 MiB |
| M4 Pro | 1024 × 1024 × 256 | 4 B | 610.69 → 607.71 | 234.71 → 5.92 | 343.52 → 316.71 | 10 MiB |
| M4 Pro | 1024 × 1024 × 256 | 4 MiB | 653.13 → 463.04 | 242.92 → 118.33 | 226.79 → 12.31 | 10 MiB |

CUDA improved in all nine cases. Small Metal observations were close
to parity. The largest slowdown was 2.08% for 512 × 256 × 256 at 4 B.
The 4 MiB case benefited most on Metal. All observed slices and products
matched the CPU reference exactly.

Peak is the shared resident budget ledger high-water mark. It counts
unique live and queued tensor roots and operation workspace. It excludes
driver memory, idle pools, the extra four-byte Metal index flag and host
readback storage. CUDA validates directly in a pinned slot on the
prefetch stream and can retain one idle observation slot up to 16 MiB.
Larger reads still need the full pinned destination during the transfer.
Metal holds the immutable buffer and copies the selected bytes on the host.

## Abort and retry

After timing each shape and slice, reject an observation and cancel a
separate request after product submission. Neither may publish output.
Verify zero pending bytes, only X and W live, unchanged snapshot contents
and successful replay from those same buffers with a fresh request after
each failure. See [CUDA](cuda/recovery.csv) and [Metal](metal/recovery.csv).
