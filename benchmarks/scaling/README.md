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
