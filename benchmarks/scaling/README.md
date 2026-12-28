# Threads and call size

The engine runs each CPU call on the thread of its caller. The host therefore
decides how many threads work, where they run and how many rows each call gets.
For the best throughput on the CPU:

- Call the engine from one thread per logical CPU.
- Keep these threads between batches, and pin each to one CPU.
- Give each call about 32 rows, and keep the packed weights between calls.

The programs in this directory show the effect of each choice on your machine.
The figures below are examples from an Intel Core i7-14700KF with 28 logical
CPUs. All programs use Float32 rows of width 1,024 and 1,024 × 1,024 matrices.

## Run the programs

Use Linux and run each program alone on an idle machine:

```bash
cd benchmarks/scaling
cargo run --release --bin c_api
cargo run --release --bin affinity
cargo run --release --bin rows_per_call
cargo run --release --features cuda --bin gpu_export
```

`affinity` and `rows_per_call` pin their threads to the CPUs of an i7-14700KF.
List the CPUs of another machine in `CPUS`, for example `CPUS=0,1,2,3`.

`gpu_export` needs an NVIDIA GPU, the CUDA driver and nvcc. If nvcc is not on
the path, set `NVCC` to its location, for example
`NVCC=/usr/local/cuda/bin/nvcc`. Add the CUDA libraries to `LD_LIBRARY_PATH` if
the program cannot find them.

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

## Choose the rows of each call

`rows_per_call` runs graphs of 1, 4 and 16 layers and divides the same batch
into calls of 16 to 128 rows. All threads share the packed weights. In the
example, 32 rows per call are fastest or within 3% of it for each graph.

Keep the packed weights if your calls have few rows. Otherwise every call with
12 rows or more copies the weights again. `te_model_execute` keeps them in the
model. In Rust, pass a `PackedInputs` to `execute_packed`. The [memory guide](../../tensor-engine-runtime/docs/memory-management.md#keep-packed-weights-on-the-cpu)
describes the memory that they take.

## Find the time spent on GPU transfers

`gpu_export` runs graphs of 1 and 16 layers on the GPU and divides the time into
uploads, downloads and the rest. The weights stay on the device. The transfers
depend on the size of the input and the result, so their share falls as the
graph gets deeper. On a GeForce RTX 4070 Ti SUPER they take most of the time for
one layer and less than a fifth for 16 layers.
