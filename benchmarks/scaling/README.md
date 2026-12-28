# Scaling benchmarks

These programs measure how the engine scales with threads, layers and rows per
call.

| Program | Measures |
| --- | --- |
| `c_api` | CPU products through `te_model_execute` and `te_matmul` from 1, 8 and 28 threads |
| `gpu_export` | A graph on the GPU, split into uploads, downloads and the rest |
| `rows_per_call` | A multilayer graph on all CPUs, by the rows of each call |
| `affinity` | New or kept threads, free or pinned |

Run one on the checked-out sources:

```bash
cd benchmarks/scaling
cargo run --release --bin c_api
cargo run --release --features cuda --bin gpu_export
```

`gpu_export` needs `nvcc`, for example `NVCC=/usr/local/cuda/bin/nvcc`, and
`LD_LIBRARY_PATH=/usr/local/cuda/lib64`.

The threads are pinned to the CPUs of an i7-14700KF. On another machine, list
its CPUs, for example `CPUS=0,1,2,3`. The programs run on Linux only.

## Results

Measured on 2026-12-27 on an Intel Core i7-14700KF and a GeForce RTX 4070 Ti
SUPER. "Before" is revision `00556e0`, or a revision with the same CPU code.

| Program | Case | Before | After | Change |
| --- | --- | ---: | ---: | --- |
| `c_api` | `te_model_execute`, 28 threads | 144 GFLOPS | 1,329 GFLOPS | Lock the device for each product, not for the call |
| `c_api` | `te_matmul`, 28 threads | 143 GFLOPS | 1,292 GFLOPS | The same |
| `gpu_export` | 1 layer | 16.9 ms | 6.5 ms | Download into the output of the caller |
| `gpu_export` | 16 layers | 40.6 ms | 29.8 ms | The same |
| `rows_per_call` | 1 layer, 32 rows per call | 18.1 ms | 9.4 ms | Keep the packed weights |
| `rows_per_call` | 4 layers, 32 rows per call | 76.1 ms | 45.9 ms | The same |
| `rows_per_call` | 16 layers, 32 rows per call | 355.8 ms | 212.0 ms | The same |

`affinity` shows what a host gains if it keeps its threads and pins them: 1,199
to 1,524 GFLOPS for one product. The engine itself does not make threads.
