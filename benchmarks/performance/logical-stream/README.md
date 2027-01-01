# Bounded logical stream validation

The [integration test](../../../tensor-engine/tests/logical_stream.rs) runs
1,031 logical rows in 64-row tiles, with a seven-row tail. Each row multiplies
a 4×2 Float32 input by a shared 2×3 matrix. The sink checks every value
against a scalar formula and requires the next contiguous output range.

| Host | Execution | Outputs checked per path | Computations | Committed ranges | Duplicate ranges | Peak GPU tensor bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4 Pro | CPU and Metal | 12,372 | 18 | 17 | 0 | 5,144 |
| black | CPU and RTX 4070 Ti SUPER | 12,372 | 18 | 17 | 0 | 5,144 |
| vostro | CPU and GeForce MX250 | 12,372 | 18 | 17 | 0 | 5,144 |

GPU plans require strict device execution. The MX250 uses PascalDevice.
Peak is the maximum session tensor charge across calls, excluding the driver.
The host payload budget of 8,192 bytes holds one 2,048-byte input and
two 3,072-byte outputs. The requested task limit was eight.

- The source returned Pending 32 times with zero work admitted. When a
  later read stalled in a separate test, existing output could still drain.
- The sink returned Pending 64 times. Both output slots stayed occupied
  and no further reads occurred.
- The sink published ranges one and four but lost both acknowledgements.
  The first recovery checked the cursor in place. For the second, the
  test changed the worker incarnation and attempt, rejected the old
  attempt and restarted from row 256. The fifth tile had been computed
  but had no commit, so the new attempt computed it again.
- Reopening after completion performed no computation. A compute error
  retained its input. Invalid cursors failed before a source read.
- A generated 1 PiB logical input (2^45 rows) resumed two tiles from
  the end with the same 8 KiB payload. Only those 128 rows were generated.
  This checks addressing and memory bounds, without measuring disk speed.

The in-memory ledger survives the simulated worker restart. The test
does not cover loss of the ledger or a network partition.

## Reproduce

On macOS run

```sh
cargo test --release -p tensor-engine --features metal --test logical_stream -- --include-ignored --nocapture --test-threads=1
```

On black run

```sh
benchmarks/performance/on-black cargo test --release -p tensor-engine --features cuda --test logical_stream -- --include-ignored --nocapture --test-threads=1
```

The measured black run used P-core CPU 8. Copy the test executable
printed by Cargo to vostro and run it with the same test flags.
