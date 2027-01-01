# Stable CUDA regions inside dynamic graphs

Measured on black, GeForce RTX 4070 Ti SUPER, driver 595.112.13,
P-core 8, release builds based on develop 8c976ed. Each link below
contains the fixture, command, controls and raw CSVs. Times are median
milliseconds per sequence or trajectory, including both prompt and decode
for language models. Positive changes mean longer execution.

| Workload | Size | Direct ms | Adaptive ms | Change | Builds | Replays | Invalidations | Process peak MiB, direct → adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Granite](granite/README.md) | 128 | 199.641 | 174.353 | −12.67% | 2 | 770 | 0 | 1630 → 1638 |
| Granite | 4096 | 373.718 | 347.489 | −7.02% | 2 | 770 | 0 | 2238 → 2246 |
| [Qwen4 Wide](qwen4/README.md) | 32 | 13.027 | 13.541 | +3.94% | 30 | 1120 | 0 | 542 → 544 |
| Qwen4 Wide | 128 | 14.358 | 14.703 | +2.40% | 30 | 1120 | 0 | 574 → 576 |
| [Wind](physics/README.md) | 256 | 51.724 | 53.701 | +3.82% | 1 | 2814 | 0 | 254 → 254 |
| Wind | 4096 | 561.692 | 577.670 | +2.84% | 1 | 16382 | 0 | 254 → 254 |
| [Weather](physics/README.md) | 1200 | 2775.727 | 2865.568 | +3.24% | 38 | 45523 | 0 | 256 → 264 |
| Weather | 2400 | 5531.305 | 5786.804 | +4.62% | 38 | 91123 | 0 | 264 → 264 |

The direct controls have zero builds, replays and invalidations. A build
counts the initial launch once. Replay counts exclude that launch and
the direct first observation. Counts include warm-up and apply to one
process of six sequences for each LLM, 11 short or four long wind
trajectories, and one weather trajectory before teardown. Process peaks
come from separate NVML sampling runs and can miss short spikes. They
include the CUDA context and driver. The workload reports also give
TE buffer or temporary memory peaks.

Granite uses a separate PreparedQ8 path with prebound buffers. It learns
which prepared shapes repeat. Its existing eager replay takes 174.344
and 348.325 ms, essentially the same warm performance. All 4,644 Granite
and 2,040 Qwen4 prediction checks against TE controls passed. The Tiny
Qwen4 test compared 1,280 logits exactly. All 21,479,424 sampled field
values agreed with direct execution.

## Interpretation

The general path stays opt-in. It builds a chain of explicit CUDA Graph
kernel nodes for repeated adjacent dense elementwise operations and fused
expressions. It keeps the normal placement walk, retains arguments to the
launch boundary and updates changed arguments before replay. Dynamic
inputs can change without invalidating the executable. A plan hit alone
does not count as a replay. The four workloads did not force an incompatible
region change once compiled. A separate test changes 32 elements to 33
at the same graph slot and observes two builds, two replays and one
invalidation. Another varies only a neighboring TopK branch and checks
that the stable branch continues to replay.

None of the three general workloads achieved lower median latency here.
The comparisons include CPU traversal, binding checks and driver updates.
They do not isolate the cost of each part. A next experiment should reuse
the placement and binding plan for stable regions while retaining direct
submission for the dynamic boundaries.

Run the region and memory pressure checks on black with

```sh
benchmarks/performance/on-black cargo test --locked --release -p tensor-engine-cuda \
    --test regions -- --ignored --test-threads=1
```
