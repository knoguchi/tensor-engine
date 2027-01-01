# CUDA graph regions in the two field simulations

All 21,479,424 sampled values matched. Replay increased median wall
time on both fixed grids. Direct submission remains the default.

| Case | Steps | Direct ms | Replay ms | Change | Captures | Replays | Invalidations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wind | 256 | 51.72 | 53.70 | +3.82% | 1 | 2,814 | 0 |
| Wind | 4,096 | 561.69 | 577.67 | +2.84% | 1 | 16,382 | 0 |
| Weather | 1,200 | 2,775.73 | 2,865.57 | +3.24% | 38 | 45,523 | 0 |
| Weather | 2,400 | 5,531.31 | 5,786.80 | +4.62% | 38 | 91,123 | 0 |

The table reports replay mode counters before teardown. Direct submission
has zero captures, replays and invalidations. The wind loop runs one
reusable region per step. Weather retains separate stage calls and host
transfers even when the kernel sequences replay.

## Reproduce

Run on black from the repository root. Build the release C library with
CUDA on PATH and use Python with NumPy. Both modes use the existing
[trajectory harness](../../../performance/cross-platform/simulations.py).

```sh
cargo build --locked --release -p tensor-engine --features cuda
dir=benchmarks/stress/replay/physics
"$dir/run.sh" direct
"$dir/run.sh" replay
python3 "$dir/report.py"
python3 "$dir/memory.py"
```

The control in [results.csv](results.csv) ran develop 8c976ed. The
script can also run the current library with capture disabled. Both
modes ran pinned to logical P-core 8 on black's RTX 4070 Ti SUPER.
The checks compare every sampled Float32 value of the final trajectory
in each mode, including all nine populations on the 256 × 96 grid and
ten fields on the 16³ weather grid. Nonfinite results fail validation.

* Wind uses a resident model loop. The 256-step run samples every 8
  steps and the 4096-step run every 64. Times are medians excluding
  one warm-up trajectory. A single model covers warm-up and all timed
  runs. Its counters therefore cover 11 × 256 or 4 × 4096 steps.
* Weather uses the standard CUDA host I/O path. The three Runge–Kutta
  stages and Kessler stage run as separate calls, with observations
  every 600 steps and a 0.5 s step. Three independent trajectories
  include graph creation during execution and exclude model loading.
  The four models share one selected device during each trajectory.
  The counters describe a single trajectory and must agree across
  all three trials.

Host and device peaks are maxima of TE's per-call temporary memory
counters. They include retained intermediate tensors while assembling
a region. They exclude caller buffers, cached constants, CUDA context
and driver allocations. The first launch counts only as a capture.
The two field simulations keep grid dimensions fixed throughout.

The [separate NVML trial](memory.csv) samples process VRAM every 1 ms
with the same build in both modes, including the CUDA context and
driver allocations. Wind peaked at 254 MiB in both modes. Weather
peaked at 256 vs 264 MiB at 1,200 steps and 264 MiB in both modes at
2,400. Sampling may miss brief peaks. The measurement uses the wind
executables and weather bridge built by run.sh. Timing logs, sampled
fields and counters are archived on black in
`~/profiles/tensor-engine/physics-replay-230`.
