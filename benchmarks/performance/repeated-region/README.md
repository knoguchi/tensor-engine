# Carry state through repeated graph regions

A step reads a fixed tuple of state tensors and that step's resident
inputs. It produces the next tuple and observations. The runtime submits
the same resolved graph on one ordered queue and retains only scheduled
observations and the latest state. A retained view keeps its parent alive.

## Measurements

Times in microseconds cover the whole sequence up to GPU completion.
The sequential baseline waits after each step. The queued baseline
submits the same steps individually and waits once. Both use the
existing plan cache. Repeat resolves the graph once per sequence and
also waits once. The dense control uses one rank-one scan over inputs
already packed in time order. It produces all projections and cannot
stop between updates.

| GPU | Workload | Steps | Sequential | Queued | Repeat | Dense | Sequential / repeat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Pro | Rank-one 2 × 17 × 11 | 7 | 1,355.5 | 252.9 | 225.5 | 171.8 | 6.01× |
| M4 Pro | Rank-one 4 × 32 × 64 | 32 | 5,454.0 | 536.1 | 495.6 | 236.1 | 11.00× |
| M4 Pro | Rank-one 2 × 64 × 65 | 129 | 14,368.9 | 877.6 | 681.4 | 296.8 | 21.09× |
| RTX 4070 Ti SUPER | Rank-one 2 × 17 × 11 | 7 | 46.4 | 30.6 | 21.0 | 6.8 | 2.21× |
| RTX 4070 Ti SUPER | Rank-one 4 × 32 × 64 | 32 | 220.9 | 123.6 | 77.1 | 17.0 | 2.87× |
| RTX 4070 Ti SUPER | Rank-one 2 × 64 × 65 | 129 | 878.8 | 491.3 | 300.4 | 55.6 | 2.93× |
| M4 Pro | Grid 31 × 47 | 17 | 2,861.6 | 329.4 | 304.4 | — | 9.40× |
| M4 Pro | Grid 192 × 256 | 64 | 9,618.5 | 658.9 | 673.8 | — | 14.28× |
| RTX 4070 Ti SUPER | Grid 31 × 47 | 17 | 219.1 | 78.6 | 76.1 | — | 2.88× |
| RTX 4070 Ti SUPER | Grid 192 × 256 | 64 | 950.2 | 388.4 | 388.2 | — | 2.45× |

The [rank-one series](rank.csv) used one fused update per step in all
three graph modes, verified by scan counters. At 129 steps, repeat cut
time by 22.36% on Metal and 38.85% on CUDA relative to the already
queued baseline. For fully packed, fixed-length sequences, the dense
kernel remained fastest. No generic loop was silently converted to it.

The [grid series](grid.csv) used a periodic five-point diffusion step
with changing scalar forcing. Most of the gain came from deferring
waits. On the larger grid repeat took 2.26% longer on Metal and 0.05%
less time on CUDA than individual queued submissions. These medians
do not establish a speedup over the queue for large grids.

## Verification and reproduction

The [rank-one test](../../../tensor-engine/tests/ordered_rank.rs)
checks final state and projections every 1, 3 or 8 steps. The
[grid test](../../../tensor-engine/tests/ordered_grid.rs) compares
the whole final field and a view of its second row every four steps with a scalar
CPU reference. Maximum absolute error was zero for every comparison
on both backends. Stopping at 11 consumed exactly 11 inputs and kept
steps 4 and 8. A separate read of a device value stopped on a sample
boundary. Earlier views and the initial state survived a rejected
short input and a retry. The [runtime tests](../../../tensor-engine-runtime/tests/repeat.rs)
check simultaneous state updates, output order, empty input, cancellation,
waits and release under shared accounting.

Measurements rotate modes, discard three warmups per mode and report
the median of nine trials. Parsing, input uploads, dense packing and
final validation downloads are outside timing. Run in the repository root.

```sh
cargo test --release --locked -p tensor-engine --features metal \
  --test ordered_grid --test ordered_rank -- --ignored --nocapture --test-threads=1
# On black, pinned to P-core 8
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda \
  --test ordered_grid --test ordered_rank -- --ignored --nocapture --test-threads=1
cargo test --locked -p tensor-engine-runtime --test repeat
```
