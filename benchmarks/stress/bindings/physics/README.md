# Persistent CUDA bindings in field simulations

Compare the current replay path with [#230 replay](../../replay/physics/README.md)
on black's RTX 4070 Ti SUPER, P-core 8. The baseline is the saved replay
series with the same inputs, sampling intervals and CUDA device.
[Results](results.csv) give median trajectory times. A positive change
means longer execution.

All 21,479,424 sampled Float32 values matched the archived trajectories
exactly. Both sizes of each simulation ran faster in this comparison.
Graph counts and peak memory did not change.

| Workload | Steps | #230 ms | Persistent ms | Change | Builds | Replays | Invalidations | Argument blocks updated / reused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wind | 256 | 53.7014 | 49.6238 | −7.59% | 1 | 2,814 | 0 | 25,253 / 56,280 |
| Wind | 4,096 | 577.6699 | 517.6089 | −10.40% | 1 | 16,382 | 0 | 147,428 / 327,640 |
| Weather | 1,200 | 2,865.5679 | 2,722.9824 | −4.98% | 38 | 45,523 | 0 | 231,209 / 231,209 |
| Weather | 2,400 | 5,786.8035 | 5,373.8401 | −7.14% | 38 | 91,123 | 0 | 462,809 / 462,809 |

Wind reused about 55% of kernel argument blocks unchanged. Weather
reused the storage for each block, but every block needed an update.
The comparison uses historical timings and cannot attribute the changes
to any single optimization. In particular, skipping unchanged arguments
cannot explain the weather result.

Wind peaked at 4,620,288 bytes of TE device temporaries and 254 MiB
of process VRAM. Weather peaked at 638,976 bytes and 264 MiB.
Host temporary peaks were 54 and 108 MiB for wind and 48 KiB for
both weather trajectories.

## Reproduce

Start from the repository root on black, with CUDA on PATH and NumPy
installed. The [comparison script](compare.py) uses the original
trajectory checks and verifies the archived measurements against the
checked-in baseline before computing deltas.

```sh
cargo build --locked --release -p tensor-engine --features cuda
saved=~/profiles/tensor-engine/physics-replay-230
(cd "$saved" && sha256sum --quiet -c SHA256SUMS)
benchmarks/stress/replay/physics/run.sh replay
dir=benchmarks/stress/bindings/physics
python3 "$dir/compare.py" "$saved/replay" > results.csv
python3 "$dir/memory.py" > memory.csv
```

Wind uses a 256 × 96 D2Q9 grid. It samples all nine populations every
8 steps for 256 steps and every 64 steps for 4,096 steps. The counters
include the warm-up trajectory and 10 or 3 timed trajectories. Weather
uses ten fields on a 16³ grid, with checks every 600 steps. Three
trajectories start with fresh models. The counters cover one trajectory
before teardown and must agree across the three trials. The comparison
uses every checkpoint from the final trajectory of each configuration.

TE peaks cover temporary host and device allocations per call. They
exclude cached weights, CUDA context and driver memory. The separate
[NVML runs](memory.csv) sample each process at approximately 1 ms
intervals, including context and driver allocations. Sampling can miss
short peaks.
