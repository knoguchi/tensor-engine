# GPU accumulation across K panels

When a shared matrix does not fit the working budget, K tiling streams
partial products. The host-merge strategy downloads each partial and
adds it to the output on the CPU. Metal can now keep the same output
allocation through the final K panel. Dense Float32 uses the beta
argument of MPS or adds the partial in Metal's element and vector
kernels. Float64 uses software binary64 multiplication and addition.
Int8 and Q8_0 reuse the quantized-product kernels and add each Float32
partial when storing it. The working budget includes the same output
tile and operation workspace in both modes.

## Mac M4 Pro and black

The same Rust example ran on the M4 Pro and on black's RTX 4070 Ti
SUPER, with black pinned to P-cores 0–15. The input shapes cover a
matrix-vector product, dense products, odd K tails, and row- and
tile-based quantized kernels. Each of eight shapes uses two budgets
that force K splitting. The benchmark keeps the same K plan in both
modes by declining only the backend's accumulation hook for the
host-merge control. Both modes use synchronous K transfers. Times are the median of five paired trials after warm-up.
CPU results use the same machine with a zero device budget.

| Backend | Weights, M×K×N | Budget | CPU ms | Host merge ms | GPU merge ms | Host readback → GPU readback |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Metal | Float32, 96×8193×1024 | 2 MiB | 25.208 | 4.464 | 4.262 | 8,448 → 384 KiB |
| CUDA | Float32, 96×8193×1024 | 2 MiB | 13.938 | 5.083 | 3.781 | 8,448 → 384 KiB |
| Metal | Float64, 7×521×97 | 128 KiB | 0.033 | 0.966 | 0.967 | 21,728 → 5,432 B |
| CUDA | Float64, 7×521×97 | 128 KiB | 0.026 | 0.242 | 0.222 | 21,728 → 5,432 B |
| Metal | Int8, 24×4099×259 | 20 KiB | 1.686 | 29.243 | 29.663 | 1,616,160 → 24,864 B |
| CUDA | Int8, 24×4099×259 | 20 KiB | 0.866 | 6.436 | 4.644 | 1,616,160 → 24,864 B |
| Metal | Q8_0, 12×4128×259 | 20 KiB | 0.188 | 14.912 | 14.807 | 808,080 → 12,432 B |
| CUDA | Q8_0, 12×4128×259 | 20 KiB | 0.207 | 3.150 | 2.283 | 808,080 → 12,432 B |

In all 16 cases per backend, the runtime reported one GPU K-streamed
product and zero CPU graph operations. The host-merge control still
adds partials on the CPU after each readback. The GPU-merge run
records at least one successful in-place addition and downloads
only the final output tiles. Logical readbacks fell 50.0% to 99.2%.
Upload bytes and logical device peaks were identical within each
pair. Metal's readback bytes count host copies from shared allocations
on unified memory.

On Metal, GPU merge ranged from 10.0% faster to 3.7% slower. On
CUDA, the existing GPU merge ranged from 3.6% to 28.4% faster.
The most constrained quantized cases issue many small panels.
CPU execution remains faster for several small or very tightly
budgeted cases.

## Precision

The benchmark compares every output to its same-machine CPU result
and checks a bound relative to the maximum reference magnitude.
The largest absolute errors on Metal, for host merge and GPU merge,
were both 0.00191 for Float32, 1.14e-13 for Float64, 0.01074 for Int8
weights, and 0.000397 for Q8_0 weights. On black, dense Float32 and Float64 maximum errors were unchanged.
CUDA's existing quantized accumulation matched the CPU reference
exactly for these cases, while host merging rounded each panel
separately. See [summary](summary.csv) for each shape and budget.

## Reproduce

On Mac and black respectively, from the repository root:

```sh
cargo run --release --locked -p tensor-engine --features metal \
  --example k_panel_accumulation > metal.csv

cargo build --release --locked -p tensor-engine --features cuda \
  --example k_panel_accumulation
cores=$(cat /sys/devices/cpu_core/cpus)
taskset --cpu-list "$cores" target/release/examples/k_panel_accumulation > cuda.csv
```

See the raw [Metal](metal.csv) and [CUDA](cuda.csv) trials.
Run [summarize.py](summarize.py) with the raw files next to it.
