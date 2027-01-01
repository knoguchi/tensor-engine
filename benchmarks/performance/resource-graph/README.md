# Resource graph validation

The [hardware probe](../../../tensor-engine/tests/resource_graph.rs) checks
one logical row of 32×32 Float32 addition and matrix multiplication with
a shared right operand. It requires device execution before publishing
the two signatures. Every output matched the CPU reference exactly on
all three machines (1,024 values per operation, dyadic inputs).
Planned and observed session peaks were both 12,288 bytes for each case.
This excludes context and driver overhead.

| Host | Backend | Pools | CPU add / GPU add (ns) | CPU product / GPU product (ns) |
| --- | --- | ---: | ---: | ---: |
| M4 Pro | Metal | 1 | 958 / 162000 | 2083 / 220208 |
| black | RTX 4070 Ti SUPER, SM 8.9 | 2 | 652 / 15056 | 1251 / 21036 |
| vostro | MX250, SM 6.1, PascalDevice | 2 | 1561 / 40987 | 2541 / 43607 |

Times are medians of seven synchronous calls after one warm-up.
CPU calls use execute. GPU calls reuse a prepared plan with host inputs
and outputs. Launch and transfer overhead dominate these small examples.
Use these numbers only as sample costs for the measured signatures.

Each pool receives a 1 MiB test budget. The probe checks a simultaneous
1 MiB CPU request and one GPU byte. Only the discrete configurations fit.
The CUDA driver reported 16,719,872,000 and 2,091,253,760 bytes respectively.
The Mac reports 51,539,607,552 bytes shared between CPU and Metal.

## Reproduce

Run the [topology simulations](../../../tensor-engine-runtime/tests/resources.rs)
with `cargo test -p tensor-engine-runtime --test resources`. These cover
two hosts with two GPUs each, storage, directed peer and staged routes,
unavailable devices, shared memory, CPU-only restart and invalid snapshots.
They perform no network transfers.

On macOS run

```sh
TE_HOST_BYTES=$(sysctl -n hw.memsize) cargo test --release -p tensor-engine --features metal --test resource_graph -- --ignored --nocapture
```

On black run

```sh
export TE_HOST_BYTES=$(($(grep MemTotal /proc/meminfo | tr -cd "0-9") * 1024))
benchmarks/performance/on-black cargo test --release -p tensor-engine --features cuda --test resource_graph -- --ignored --nocapture
benchmarks/performance/on-black cargo test --release -p tensor-engine-cuda --test pascal -- --ignored
```

For vostro copy the Linux x86-64 test executables printed by Cargo,
set TE_HOST_BYTES on the destination and run each with
`--ignored --nocapture`. The probe selects PascalDevice for SM 6.1.
The separate Pascal test passed on both Linux hosts with three logical
rows, partial blocks, a shared weight and strict rejection of subtraction.
