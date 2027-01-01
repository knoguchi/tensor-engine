# Metal dispatch reuse on field simulations

On an Apple M4 Pro, all 21,479,424 sampled values matched exactly.
The graph pool peak and per-call temporary peaks stayed unchanged.

| Case | Steps | Previous ms | Persistent ms | Change | Graph allocations | Peak pool bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wind | 256 | 64.983 | 56.804 | −12.59% | 16 → 16 | 5,406,828 |
| Wind | 4,096 | 787.182 | 787.268 | +0.01% | 16 → 16 | 5,406,828 |
| Weather | 1,200 | 2,114.1202 | 2,034.6990 | −3.76% | 18,072 → 86 | 1,376,264 |
| Weather | 2,400 | 3,941.8497 | 3,675.6133 | −6.75% | 36,072 → 86 | 1,376,264 |

In the first implementation, the default idle trimming policy discarded
buffers between weather stages. Even with dispatch caching enabled, we
counted 18,072 and 36,072 allocations. After setting a finite retention
limit within the C device budget, we reran only the persistent policy
using `--reuse-previous`. The previous policy kept its original timings
and snapshots. Individual times vary appreciably across runs.

Weather reused physical buffers across different operations. It recorded
zero same-slot hits despite 278,180 and 556,580 dispatch plan hits.
Wind recorded 25,345 and 147,450 same-slot hits. Its long run took
essentially the same time with both policies.

## How to reproduce

Run from the repository root on macOS with NumPy installed.

```sh
cargo build --locked --release -p tensor-engine --features metal
dir=benchmarks/stress/metal-bindings/physics
python3 "$dir/compare.py" --trials target/field-trials.csv > target/field-results.csv
```

The script uses the standard [C API simulations](../../../performance/cross-platform/simulations.py).
By default the two policies use the same release binary with `TE_METAL_BINDINGS`
unset or set to `1`. Short runs start with the previous policy and
long runs start with persistent bindings. Both use
`TE_METAL_BINDING_TRACE=1`. Use `--report-only` to recheck local
snapshots in `target/metal-bindings/physics` without running the GPU.

[Individual timings](trials.csv) are in milliseconds. [Summary rows](results.csv)
report medians and maxima of physical graph allocations, peak pool capacity
in bytes, dispatch plan builds and hits, and same-slot buffer reuse.
Pool capacity covers Metal graph buffer lengths, excluding driver
overhead. The per-call host and device temporary peaks reported by the
C API have a different scope. Do not sum them with the pool capacity.

* Wind uses the 256 × 96 cylinder fixture. The 256-step run samples
  all nine populations every 8 steps. The 4,096-step run samples every
  64 steps. Counters cover a warm-up plus 10 or 3 measured trajectories
  on a single model and repeat on every row for that run.
* Weather uses a 16³ grid with ten fields saved every 600 steps.
  Each of three trajectories uses a fresh device. The first of four
  model releases reports the counters for that trajectory. Simulation
  checks enforce finite fields, valid water and density, and conservation.

The comparison checks every sampled Float32 value of the last trajectory
for each size and rejects missing checkpoints, nonfinite values and any
numeric difference.
