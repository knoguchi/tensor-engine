# Threads and call size

The engine runs each CPU call on the thread of its caller. The host therefore
decides how many threads work, where they run and how many rows each call gets.
For the best throughput on the CPU:

- Call the engine from one thread per logical CPU.
- Keep these threads between batches, and pin each to one CPU.

The programs in this directory show the effect of each choice on your machine.
The figures below are examples from an Intel Core i7-14700KF with 28 logical
CPUs. All programs use Float32 rows of width 1,024 and 1,024 × 1,024 matrices.

## Run the programs

Use Linux and run each program alone on an idle machine:

```bash
cd benchmarks/scaling
cargo run --release --bin c_api
cargo run --release --bin affinity
```

`affinity` pins its threads to the CPUs of an i7-14700KF. List the CPUs of
another machine in `CPUS`, for example `CPUS=0,1,2,3`.

## Call from several threads

`c_api` calls `te_model_execute` and `te_matmul` from 1, 8 and 28 threads at
once, without a device. In the example, 28 threads reach about nine times the
throughput of one. The [C API guide](../../tensor-engine/docs/c-api.md) lists
the rules for calls from several threads.

## Keep and pin the threads

`affinity` makes new threads for each batch or keeps them, and lets them move
between CPUs or pins each to one. In the example, threads that are both kept and
pinned are about 30% faster than the other three combinations. Neither helps
much alone.
