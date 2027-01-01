# Qwen4 Wide CUDA region replay

Compare direct submission and automatic region replay using the same CUDA
release build, 512 MiB resident budget and Float32 products. The two-layer
synthetic [Wide fixture](../../README.md#reproduce) receives prompt IDs
`(4 + 17*i) % 8191` and the next 16 IDs as fixed decode inputs. Each run
starts with empty sequence state and checks all 17 top-1 IDs against the
[saved TE reference](../../qwen-cuda/fast.csv).

## Results on RTX 4070 Ti SUPER

| Prompt | Mode | Prefill ms | Decode 16 ms | Total ms | Change | Pool peak MiB | NVML peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Direct | 1.717 | 11.315 | 13.027 | — | 314.378 | 542 |
| 32 | Replay | 1.751 | 11.756 | 13.541 | +3.94% | 314.379 | 544 |
| 128 | Direct | 2.219 | 12.102 | 14.358 | — | 344.906 | 574 |
| 128 | Replay | 2.222 | 12.447 | 14.703 | +2.40% | 344.912 | 576 |

Replay slowed both prompt lengths. Most of the difference was in decode.
The measured time includes preparing the graph and rebinding arguments.
The measurements do not isolate individual sources of overhead.

For either length each replay process recorded 30 captures, 1,120 replays
and zero invalidations across six sequences. Direct execution recorded
zero for all three. Both modes made 379 resident submissions and reported
359 structural plan hits per warm sequence. The median warm replay
sequence had 198 executable launches from cache. Counts vary as the cache
fills, so multiplying this median by six overstates the total.

All 2,040 predictions from the timing rounds (including cold runs) matched
the saved TE results at 34 distinct positions. The tiny checkpoint test
also compared 1,280 decode logits exactly across alternating prompt shapes,
changed token order and sequence resets. Neither case establishes full
model parity with llama.cpp.

## Reproduce on black

The benchmark pins each inference process to P-core 8. Run from the
repository root with Python 3.11 or later and NVIDIA Management Library
available. Set `WIDE` to the fixture directory.

```sh
benchmarks/performance/on-black cargo test --locked --release -p tensor-engine-llm --features cuda,qwen4 --lib cuda_region_replay_uses_current_tokens_and_state -- --ignored
cargo build --locked --release -p tensor-engine-llm --features cuda,qwen4 --example qwen4
python3 benchmarks/stress/replay/qwen4/run.py "$WIDE" /tmp/qwen-trials.csv
```

In the [raw trials](trials.csv), round 0 samples process memory through
NVML at approximately 1 ms intervals. Its timings are excluded. Other
rounds alternate which mode runs first. Each process runs one cold
sequence (run 0) and five warm sequences. Warm medians use 10 sequences
at 32 tokens and 40 at 128 tokens. Total time is the median of the sum
of prefill and 16 decode durations. Initialization outside these phases,
state reset, counter reads and result checks are excluded.

Counts in the CSV are increments per sequence. A capture includes the
first execution. A replay launches an existing executable. A structural
plan hit can occur without either. Pool peak is the running high-water
mark for TE's resident graph-buffer pool. Process peak is the maximum
observed over a separate six-sequence process, including driver and
context memory, and can miss brief spikes.
