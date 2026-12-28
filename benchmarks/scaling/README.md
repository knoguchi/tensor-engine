# Runtime optimization

The engine runs each CPU call on the thread of its caller and never makes
threads. To use all CPUs, split a batch by rows and call the engine from several
threads. How you do this decides how much of the machine you get.

## Keep and pin the threads

For the best throughput, do both of the following:

- **Keep the threads** between batches, for example in a thread pool.
- **Pin each thread** to its own CPU, so that the system does not move it.

### Pin a thread

On Linux, call this function once at the start of each thread:

```c
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>

int pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}
```

It returns zero on success. Use a different CPU for each thread. `lscpu -e` lists
the CPUs and shows which of them share a core. Pin threads only if your program
has these CPUs to itself. A pinned thread cannot move away from a busy CPU.

### Effect of thread affinity

This example multiplies 8,192 Float32 rows of width 1,024 by a 1,024 × 1,024
matrix. It uses 28 threads and 128 rows per call on an Intel Core i7-14700KF,
which has 28 logical CPUs. A move means that a thread runs on another CPU than
after its previous call.

| Threads | Pinned | Median ms | GFLOPS | Moves per batch |
| --- | --- | ---: | ---: | ---: |
| New for each batch | No | 14.4 | 1,191 | 6 |
| New for each batch | Yes | 14.5 | 1,189 | 0 |
| Kept | No | 14.1 | 1,223 | 21 |
| Kept | Yes | 11.1 | 1,555 | 0 |

Kept and pinned threads are about 30% faster. Neither helps much alone. The
likely reason is that a thread works best on a CPU whose caches already hold its
data. Kept threads lose this when they move, and new threads never have it.

## Keep the packed weights

A CPU product with 12 rows or more first copies a floating-point weight matrix
into panels. Keep these copies, so that only the first call makes them:

- In C, load the model once with `te_model_load` and use it for all calls and
  threads. `te_model_execute` keeps the copies in the model.
- In Rust, make one `PackedInputs` for each graph and pass it to
  `execute_packed` in all calls and threads.

The copies take up to as much memory as the weights. The [memory guide](../../tensor-engine-runtime/docs/memory-management.md#keep-packed-weights-on-the-cpu)
lists the rules.

## Choose the rows of each call

Start with 32 rows per call if you keep the packed weights. On the i7-14700KF
this was the fastest size or within 3% of it, for graphs of 1, 4 and 16 layers
of width 1,024. If you do not keep them, use 64 rows or more, because each call
copies the weights again.

## Measure your machine

Run the benchmarks on Linux while the machine is idle:

```bash
cd benchmarks/scaling
CPUS=0,1,2,3 cargo run --release --bin affinity
CPUS=0,1,2,3 cargo run --release --bin rows_per_call
```

`CPUS` lists the CPUs to use, with one thread for each. Without it, the programs
use the 28 CPUs of an i7-14700KF. `affinity` prints three rounds of the table
above. `rows_per_call` prints the time of a batch for 16 to 128 rows per call.
