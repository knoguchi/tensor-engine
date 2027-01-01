# Metal component measurements

M4 Pro, release builds. Each isolated change was measured against the
pre-change implementation. These are component medians, with no claim
about end-to-end throughput. Run one filter at a time, outside other GPU work.

| Probe | Before µs | After µs | Scope |
| --- | ---: | ---: | --- |
| [W × x](gemv-results.csv), 1024² | 16.70 | 10.80 | Per product in a chain of 32 |
| x × Wᵀ, 1024² | 32.00 | 10.65 | Per product |
| x × Wᵀ, 1024 × 4096 | 57.23 | 58.37 | Per product |
| [Flat Gather](gather-component.csv), 4096 elements | 182.21 | 166.69 | 32 dependent reads |
| Flat Gather, 221184 elements | 556.10 | 268.52 | 32 dependent reads |
| [Queue completion](queue_runs.csv), 257 adds | 563.85 | 568.15 | Submission and completion |
| [Readback registration](readback_runs.csv), 1024 requests | 152.10 | 33.67 | Registration and early waits |

The projection test alternates five pairs, each with five warm-ups and 31
samples. Ten of twelve medians improved. The 37 × 65 forward and 1024 × 4096
transposed products took 1.0% and 2.0% longer. The SIMD reduction can change
rounding relative to the old transposed path. Gather and queue tests use eight
pairs. Gather preserves payload bits and checks invalid indices. Waiting on
the last command reduced completion waits from 4343 to 303 in a separate
trace of 101 repetitions of 8/65/257 additions. Elapsed time was nearly flat
for 65 and 257. The readback test includes immediate waits for every third request.
It excludes the final drain of deferred copies.

```sh
cargo test --release --locked -p tensor-engine-metal --lib resident_gemv -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test flat_gather -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test queue_completion -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test queue_readbacks -- --ignored --nocapture
```
