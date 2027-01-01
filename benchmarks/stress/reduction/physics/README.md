# Reduction fusion on the standard field workloads

## Scope

Both workloads are controls for unintended changes. The standard
[D2Q9 graph](../../../../examples/lbm/lbm.py) computes density by adding
nine slices. It has no explicit reduction node. The [weather model](../../../../examples/weather/run.py)
uses elementwise steps and gathers. Its conservation checks sum fields
in NumPy outside the device graph. We left both graphs unchanged.

## Results

For each backend, all 21,479,424 sampled values matched exactly across
policies. The new dispatch counter remained zero. Both backends recorded
the same number of launches per trajectory with fusion disabled and
enabled. Timing changes in these controls do not establish a benefit
from fusion.

| Backend | Workload | Steps | Off ms | On ms | Change | Launches per trajectory | Peak TE device bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Metal | Wind | 256 | 58.599 | 60.377 | +3.03% | 5,888 | 4,521,984 |
| Metal | Wind | 4,096 | 857.772 | 795.797 | -7.23% | 94,208 | 4,521,984 |
| Metal | Weather | 1,200 | 2,184.813 | 2,284.092 | +4.54% | 294,000 | 491,520 |
| Metal | Weather | 2,400 | 3,980.957 | 3,947.410 | -0.84% | 588,000 | 491,520 |
| CUDA | Wind | 256 | 49.915 | 49.976 | +0.12% | 5,888 | 4,521,984 |
| CUDA | Wind | 4,096 | 544.392 | 543.520 | -0.16% | 94,208 | 4,521,984 |
| CUDA | Weather | 1,200 | 2,666.751 | 2,696.155 | +1.10% | 294,000 | 491,520 |
| CUDA | Weather | 2,400 | 5,378.931 | 5,362.490 | -0.31% | 588,000 | 491,520 |

[Metal](metal.csv) graph pool peaks were 5,406,828 bytes for wind and
1,376,264 bytes for weather in both modes. [CUDA](cuda.csv) process
peaks were 254 MiB for wind and 264 MiB for long weather. Short weather
measured 256 MiB off and 264 MiB on. Its TE temporary peak was unchanged.
The process measurement includes context and driver allocations.

Times are medians per trajectory. See the [Metal](metal-trials.csv)
and [CUDA](cuda-trials.csv) samples for individual timings.

## Method

Compare the same release binary with `TE_DISABLE_REDUCTION_FUSION=1`
and the default policy. The short cases run in that order and the long
cases reverse it. Use direct submission on CUDA and the default Metal pool
policy on Apple M4 Pro. All Linux trials and GPU diagnostics run on
black's GeForce RTX 4070 Ti SUPER pinned to logical P-core 8.

* Wind uses 256 × 96 cells, all nine populations and one warm-up trajectory.
  The short run saves every eighth step and times ten trajectories. The
  long run saves every 64th step and times three.
* Weather uses a 16³ grid, ten fields, one checkpoint every 600 steps
  and three timed trajectories. Each uses a fresh device and four models.
  The timing excludes model preparation and includes the simulator's
  standard validity checks.
* Compare all finite Float32 checkpoints from the final trajectory of
  each configuration on the same backend. Any numeric difference,
  missing snapshot or unexpected trial count fails the report.
* Metal counts device dispatches at the first model release. On CUDA, a separate
  [CUPTI observer](launches.c) counts successful driver kernel launches
  and rejects graph replay. Wind launch totals include warm-up and all
  timed trajectories. Weather totals cover one trajectory. The reduction
  counter is cumulative across a device's models.
* Both report per-call host and device temporary memory in bytes. The
  additional peak is Metal graph pool capacity or sampled CUDA process
  memory. NVML sampling runs separately at roughly 1 ms intervals and
  can miss shorter spikes. The scopes differ across backends.

## Reproduce

From the repository root with NumPy installed, run on each host. Use
`gpu=cuda` on black with CUDA and CUPTI available. Set `CUDA_HOME` if
the toolkit is outside `/usr/local/cuda`.

```sh
gpu=metal
cargo build --release --locked -p tensor-engine --features "$gpu"
dir=benchmarks/stress/reduction/physics
python3 "$dir/run.py" --trials "target/$gpu-trials.csv" >"target/$gpu.csv"
```

The [harness](run.py) uses the [shared simulation runner](../../../performance/cross-platform/simulations.py).
Use `--report-only` to recheck saved results under `target/reduction/physics`.
