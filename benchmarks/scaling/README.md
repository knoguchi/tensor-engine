# Threads and call overhead

The engine runs each CPU call on the thread of its caller, so the host decides
how well a machine is used. On an Intel Core i7-14700KF, 28 threads that call
the C API at once are about nine times as fast as one. Threads that the host
keeps and pins are about 30% faster than new threads for each batch.

## Reproduce the measurements

Use Linux and run each program alone on an idle machine:

```bash
cd benchmarks/scaling
cargo run --release --bin c_api
cargo run --release --bin affinity
cargo run --release --bin rows_per_call
cargo run --release --features cuda --bin gpu_export
```

`affinity` and `rows_per_call` pin their threads to the CPUs of an i7-14700KF.
List the CPUs of another machine in `CPUS`, for example `CPUS=0,1,2,3`. `gpu_export` needs an
NVIDIA GPU, the CUDA driver and nvcc. If nvcc is not on the path, set `NVCC` to
its location, for example `NVCC=/usr/local/cuda/bin/nvcc`. Add the CUDA
libraries to `LD_LIBRARY_PATH` if the program cannot find them.

All programs use Float32 rows of width 1,024 and 1,024 × 1,024 matrices. The
results below are from 2026-12-27, with rustc 1.100.0-nightly (e7769602a).
"Before" is revision `00556e0`.

## Call the C API from several threads

`c_api` multiplies 128 rows per call, 60 times on each thread. No device is
set. Before, a call held the device lock until it returned, even without a
device, so only one thread could work at a time. Now only products on the
device take the lock.

| Function | Threads | Before, GFLOPS | After, GFLOPS |
| --- | ---: | ---: | ---: |
| `te_model_execute` | 1 | 147 | 139 |
| `te_model_execute` | 8 | 142 | 761 |
| `te_model_execute` | 28 | 144 | 1,294 |
| `te_matmul` | 1 | 141 | 151 |
| `te_matmul` | 8 | 141 | 717 |
| `te_matmul` | 28 | 147 | 1,272 |

The [C API guide](../../tensor-engine/docs/c-api.md) lists which calls may run
at the same time.

## Return results from the GPU

`gpu_export` runs a graph of 1 or 16 layers on a GeForce RTX 4070 Ti SUPER
(driver 595.112.07, nvcc 13.1.115). Each layer is a product, a bias and a
sigmoid. A batch has 8,192 rows, so the result takes 32 MiB. The weights stay on
the device between calls.

Before, the runtime downloaded the result into new memory and then copied it to
the output of the caller. Now it downloads into the output. The table shows
median milliseconds over 21 batches.

| Layers | Revision | Total | Upload | Download | Rest |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Before | 16.2 | 2.3 | 2.4 | 11.5 |
| 1 | After | 6.4 | 2.3 | 2.8 | 1.3 |
| 16 | Before | 40.4 | 2.3 | 2.4 | 35.6 |
| 16 | After | 29.7 | 2.4 | 2.8 | 24.6 |

Both graphs save about 10 ms, because the cost of the copy depends on the size
of the result and not on the number of layers. The [memory guide](../../tensor-engine-runtime/docs/memory-management.md)
describes when a result takes the direct path.

## Keep and pin the threads

`affinity` multiplies batches of 8,192 rows on 28 threads, 128 rows per call.
It makes new threads for each batch or keeps them, and lets them move between
CPUs or pins each to one. The table shows the median of three rounds of 60
batches.

| Threads | Pinned | Median ms | GFLOPS |
| --- | --- | ---: | ---: |
| New for each batch | No | 14.4 | 1,191 |
| New for each batch | Yes | 14.5 | 1,189 |
| Kept | No | 14.1 | 1,223 |
| Kept | Yes | 11.1 | 1,555 |

Do both: neither helps much alone. The rounds with kept and pinned threads
ranged from 1,324 to 1,580 GFLOPS.

## Choose the rows of each call

`rows_per_call` runs graphs of 1, 4 and 16 layers on 28 kept and pinned threads.
It divides a batch of 8,192 rows into calls of 16 to 128 rows. Before, every
call copied each weight matrix into panels, so calls with few rows were slow.
Now the threads share one `PackedInputs`, which keeps these copies. The table
shows median milliseconds per batch.

| Rows per call | 1 layer, before | After | 4 layers, before | After | 16 layers, before | After |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 20.8 | 9.3 | 102.1 | 44.3 | 473.9 | 255.3 |
| 32 | 17.5 | 8.6 | 75.1 | 45.4 | 324.4 | 211.4 |
| 64 | 16.0 | 12.7 | 65.8 | 49.9 | 261.2 | 216.0 |
| 128 | 12.8 | 12.8 | 62.4 | 52.1 | 270.6 | 224.2 |

With kept copies, 32 rows per call are a good choice for all three graphs.
The times for one layer varied by up to about 3 ms between runs of the program.

`te_model_execute` keeps the copies in the model. In Rust, pass a `PackedInputs`
to `execute_packed`. The [memory guide](../../tensor-engine-runtime/docs/memory-management.md#keep-packed-weights-on-the-cpu)
describes the memory that the copies take.
