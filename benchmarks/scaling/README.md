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
```

`affinity` pins its threads to the CPUs of an i7-14700KF. List the CPUs of
another machine in `CPUS`, for example `CPUS=0,1,2,3`.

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
