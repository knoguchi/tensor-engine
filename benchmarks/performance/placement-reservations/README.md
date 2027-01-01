# Measured placement and reservations

The [fixture](../../../tensor-engine/examples/placement.rs) runs a Float32
[192,128] × [128,64] product. The M4 Pro dispatches independent row
ranges to Metal and two persistent Linux workers over SSH. GPU execution
is mandatory. Every calibration, comparison and recovery output matched
the unsplit CPU calculation exactly on small dyadic input values.

## Results

Assignments list M4 Pro, black and vostro in that order. Equal placement
uses 64 rows per GPU. Execution includes admission, dispatch, packing,
transfers, computation, waiting, merge and lease release. Medians cover
nine measured runs per method after one warm-up, alternating method order.
The automatic plan was built once per case and reused. Calibration and
connection setup are outside both timings.

| Available worker payload | Auto rows | Equal ms | Auto ms | Reduction | Auto planning ms | Predicted ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reported headroom | 192 / 0 / 0 | 12.094 | 1.136 | 90.61% | 0.506 | 0.220 |
| Mac limited to 96 rows | 96 / 96 / 0 | 10.173 | 6.556 | 35.56% | 0.404 | 5.620 |
| Mac and black limited to 80 each | 80 / 80 / 32 | 11.053 | 10.596 | 4.14% | 0.366 | 8.011 |

The last difference is small relative to network variation. One automatic
run took 101 ms. Adding the single planning sample to that case's median
leaves only about 0.8% relative to equal execution. The estimates omit
host coordination and contention between concurrent transfers. They
underpredicted all three medians. These results cover this workload and
network only.

The limits use competing logical reservations, without exhausting physical
memory. A fragment needs 32,768 bytes for the weights plus 768 bytes per
row. A 96-row limit leaves 106,496 bytes and an 80-row limit leaves 94,208.
The reservation covers worker tensor payload. The host owns the input
snapshot, merge buffers and transport staging outside these limits.

## Calibration

| Worker | Available bytes | 64-row local call µs | 64-row SSH overhead ms | Effective MB/s |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro Metal | 40,200,159,232 | 403.667 | 0 | local |
| black RTX 4070 Ti SUPER | 15,658,778,624 | 37.657 | 6.600 | 19.09 |
| vostro MX250 | 2,051,932,160 | 384.994 | 9.185 | 7.50 |

Metal uses its recommended working set less current Metal allocations.
CUDA uses free bytes reported by the driver. Each local call includes
graph setup, host-device copies and a synchronized return. For every
multiple of 16 rows up to 192, the fixture takes five samples after a
warm-up. It subtracts worker time from round-trip time and uses the
median effective payload rate over all shapes in both directions.
Startup is folded into that rate. The local endpoint represents host data
and Metal on the same machine. No extra local link charge is applied.

[Raw observations](measurements.txt) record worker indices 0, 1 and 2.
Sample fields are worker, rows, local ns and additional transport ns.
Pool fields are worker, available bytes and bytes/s. Case fields include
both sets of wall-clock samples in ns.

## Contention and loss

- Both constrained cases rejected a second equal reservation without
  changing any balance. Dropping the first restored every pool.
- With 80 rows of local capacity, the coordinator closed the dedicated
  black worker after reservation and before dispatch, then reported loss.
  The old lease and stale plan were rejected. After teardown the replacement
  ran 80 / 0 / 112 in 12.289 ms and matched all 12,288 values. This exercises
  host-reported loss, without resetting a physical GPU or detecting a hang.
- [Runtime tests](../../../tensor-engine-runtime/tests/placement_reservations.rs)
  compare predicted finish times to exhaustive search in 144 small cases,
  race two clients, check expiry, shared pools, unknown timings and a K tail.

## Reproduce

From a matching checkout on black build the worker and place it beside
the benchmarks directory. Copy the same executable to vostro.

```sh
cargo build --release --locked -p tensor-engine --features cuda --example placement
cp target/release/examples/placement place250
```

On the Mac supply absolute remote directories containing place250. The
fixture pins black with benchmarks/performance/on-black (P-core 8).

```sh
cargo run --release --locked -p tensor-engine --features metal --example placement -- "$BLACK_DIR" "$VOSTRO_DIR"
cargo test --release -p tensor-engine-runtime --test placement_reservations
```
