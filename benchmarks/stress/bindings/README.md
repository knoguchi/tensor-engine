# Persistent CUDA region bindings

Compare release builds on black's RTX 4070 Ti SUPER, driver 595.112.13,
logical P-core 8. The reference is the [saved #230 replay series](../replay/README.md).
We ran only the new implementation. Times are medians per sequence
(prompt and decode together) or trajectory. Negative changes mean less
time. Graph counts and sampled process GPU memory peaks were identical
in the two series, so the table shows each once.

| Workload | Tokens or steps | #230 ms | Persistent ms | Change | Builds / replays / invalidations | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite | 128 | 174.353 | 174.364 | +0.01% | 2 / 770 / 0 | 1638 |
| Granite | 4096 | 347.489 | 347.758 | +0.08% | 2 / 770 / 0 | 2246 |
| Qwen4 Wide | 32 | 13.541 | 13.315 | −1.67% | 30 / 1120 / 0 | 544 |
| Qwen4 Wide | 128 | 14.703 | 14.793 | +0.61% | 30 / 1120 / 0 | 576 |
| Wind | 256 | 53.7014 | 49.6238 | −7.59% | 1 / 2814 / 0 | 254 |
| Wind | 4096 | 577.6699 | 517.6089 | −10.40% | 1 / 16382 / 0 | 254 |
| Weather | 1200 | 2865.5679 | 2722.9824 | −4.98% | 38 / 45523 / 0 | 264 |
| Weather | 2400 | 5786.8035 | 5373.8401 | −7.14% | 38 / 91123 / 0 | 264 |

All 2,568 prediction IDs and 21,479,424 sampled field values matched
exactly. TE allocation peaks also stayed unchanged. The NVML samples
come from separate runs and can miss brief spikes. Counts include
warm-up and exclude teardown. They cover six sequences for each model,
11 short or four long wind trajectories, and one weather trajectory.

* [Model data and commands](models/README.md) cover the already prepared
  Granite Q8_0 control and the two-layer synthetic Float32 Qwen4 Wide
  fixture. Neither shows a consistent improvement. Both Qwen4 lengths
  still favor the saved direct path.
* [Field data and commands](physics/README.md) cover D2Q9 and the
  Runge–Kutta simulation. Both now beat the saved direct controls.
  Wind skipped about 55% of node updates. Weather reused argument
  storage but updated every node. Historical comparisons cannot isolate
  the contribution of slot placement, argument reuse or system load.

## What persists

The CUDA pool prefers an idle slot by graph identity, value and size.
Views and live outputs retain exclusive ownership of their storage
until the last reference drops. The region cache retains the command
sequence, shapes and typed arguments without holding the allocations
alive. A changed address requires a node update. A changed shape or
kernel sequence can invalidate the executable. The
[CUDA tests](../../../tensor-engine-cuda/tests/regions.rs) exercise
unchanged bindings, retained snapshots, trimming, shape changes,
pressure and retry after invalid input.

```sh
benchmarks/performance/on-black cargo test --release -p tensor-engine-cuda --test regions -- --ignored --test-threads=1
```
