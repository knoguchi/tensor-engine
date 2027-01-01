# Partition and exchange validation

The [host fixture](../../../tensor-engine/examples/partition_exchange.rs)
runs a Float32 product of [37,31] and [31,13]. The M4 Pro coordinates
two Linux workers through SSH pipes and computes the first fragment on
Metal. The other workers run on black (RTX 4070 Ti SUPER, cuBLAS_SGEMM,
P-core 8) and vostro (MX250, pascal_matmul). Each plan requires device
execution. Metal does not report a kernel name through last_kernel.

Each machine first computed the entire product with one GPU and checked
all 481 elements against its unsplit TE CPU result. The coordinator also
checked each remote partial against the corresponding CPU computation
and both merged tensors against the full reference. Every comparison
was exact. Inputs are small multiples of 1/8 and 1/16 so that this fixture
isolates indexing, exchange and ordering errors from rounding.

| Split | Mac / black / vostro extents | Sent (B) | Returned (B) | Dispatch through merge | Equal outputs |
| --- | --- | ---: | ---: | ---: | ---: |
| Output rows | 13 / 12 / 12 | 6,200 | 1,248 | 277.54 ms | 481 / 481 |
| K | 11 / 10 / 10 | 4,000 | 3,848 | 247.11 ms | 481 / 481 |

The fixture checks actual packed input and received output lengths
against planned network payloads, excluding SSH framing and local
copies. Row splits replicate the right operand. K splits send disjoint
slices of both inputs and return two full partial matrices. Replies are
merged in increasing K order, independent of their arrival order.
One wall-clock sample per split includes SSH, worker startup, device
initialization, packing, reference checks and waiting for both workers.
These times cannot establish steady-state throughput or speedup.

## Reproduce

Use a checkout with the same sources on Mac and black. From the root
on black, build the Linux executable and check the single-worker control.

```sh
cargo build --release --locked -p tensor-engine --features cuda --example partition_exchange
cp target/release/examples/partition_exchange exchange249
benchmarks/performance/on-black ./exchange249
```

Copy that executable to a private directory on vostro and run
`./exchange249` there. From the Mac run the following with the two
absolute remote directories containing the executables. The black
directory must also contain the P-core wrapper.

```sh
cargo run --release --locked -p tensor-engine --features metal --example partition_exchange -- "$BLACK_DIR" "$VOSTRO_DIR"
cargo test --release -p tensor-engine-runtime --test resources
```

The [logical-worker tests](../../../tensor-engine-runtime/tests/resources.rs)
cover nonzero offsets, asymmetric work sizes, clipped stencil halos, fewer
elements than workers, reduction order, missing or duplicate results,
snapshot mismatches, unavailable routes and joint pool capacity.
The fixture uses a trusted host transport and a single outstanding
request per remote process. It does not provide recovery or reservations.
