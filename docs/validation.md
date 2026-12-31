# Cross-platform validation

## v0.5.0 release validation

**The extended weather comparison remains open.** On
[develop at 5df4a24](https://github.com/knoguchi/tensor-engine/commit/5df4a24a4bb408e1dd891d10d140ef97f24069c2)
all four backends agreed throughout the wind tunnel run and within the
existing weather limits through 600 simulated seconds. At 900 and 1,200
seconds, 48 field comparisons exceeded those limits. Extending the run
towards 1,800 seconds triggered a stability check on all four backends.

### Time and working memory

Each time is the median of [three release runs](../benchmarks/performance/cross-platform/v0.5.0/times.csv).
Each memory pair is the peak host / device bytes reported by TE, taking the
maximum for each space over all calls and trials. The numbers exclude Python
arrays, caller tensors outside the measured call, cached allocations and
driver overhead. Metal uses unified memory. Zero host bytes for Metal weather
means the measured TE calls needed no tracked host scratch space.

| Backend | Wind, ms | Wind host / device bytes | Weather, ms | Weather host / device bytes |
| --- | ---: | ---: | ---: | ---: |
| Apple M4 Pro CPU | 3,100.04 | 114,130,944 / 0 | 4,919.05 | 425,992 / 0 |
| M4 Pro Metal | 932.08 | 113,246,208 / 4,521,984 | 5,672.92 | 0 / 524,288 |
| Intel Core i7-14700KF CPU | 4,129.38 | 114,130,944 / 0 | 4,583.67 | 425,992 / 0 |
| RTX 4070 Ti SUPER CUDA | 556.63 | 113,246,208 / 4,521,984 | 6,276.07 | 49,152 / 524,288 |

**Wind tunnel.** The 256 × 96 cylinder at Reynolds number 100 ran for
4,096 D2Q9 steps. TE collected all nine populations every 64 steps. The
timer covers the loop and collection after one warm-up, excluding the final
read into caller memory. The sampled history alone occupies 54 MiB.
All 384 comparisons (64 samples × six backend pairs) were exact. Metal
ran 3.33× and CUDA 7.42× as fast as their respective CPUs.

**Weather.** A 16 × 16 × 16 warm bubble ran for 2,400 steps of 0.5 seconds.
Timing includes Python stepping, safety checks and four checkpoint copies,
excluding setup and file writes. The default Metal path retains fields
between stages and overlaps readback. CUDA uses host buffers between calls.
On this small problem Metal took 15.3% longer than the Mac CPU and CUDA
took 36.9% longer than the Linux CPU.

### Execution placement

A [separate instrumented build](../benchmarks/performance/cross-platform/simulation_placement.py)
counted executed graph operations after fusion on each call, without enabling
synchronous runtime profiling. Every recorded output matched its uninstrumented
counterpart. Both GPUs executed the same [operation counts](../benchmarks/performance/cross-platform/v0.5.0/placement.csv)
with zero CPU fallback. Python control, checks and transfers still use the
host. These counts describe materialized operations, which can issue multiple
hardware commands.

| Stage | Calls per run | CPU-only ops per call | GPU ops per call | Of which fused |
| --- | ---: | ---: | ---: | ---: |
| Wind loop body | 4,096 | 193 | 14 | 12 |
| Each of three Runge–Kutta stages | 2,400 | 571 | 129 | 60 |
| Warm rain | 2,400 | 321 | 37 | 30 |

### Weather limits

The [six pairwise comparisons](../benchmarks/performance/cross-platform/v0.5.0/errors.csv)
use the [existing field tolerances](../examples/weather/compare.py) without
relative allowances. Both CPUs agreed exactly on all ten fields at all four
checkpoints. The table shows the largest absolute differences over all pairs.

| Simulated seconds | Outside limits / 60 | Eastward wind (m/s) | Vertical wind (m/s) | Accumulated rain (mm) |
| ---: | ---: | ---: | ---: | ---: |
| 300 | 0 | 0.000769 | 0.00137 | 0 |
| 600 | 0 | 0.00707 | 0.00833 | 0.00000111 |
| 900 | 17 | 0.0632 | 0.0182 | 0.0000503 |
| 1,200 | 31 | 0.251 | 0.0715 | 0.0000514 |
| Limit | | 0.02 | 0.02 | 0.00001 |

At 1,200 seconds, the maximum eastward wind difference against the local CPU
was 0.251 m/s on Metal and 0.117 m/s on CUDA. All four runs kept the absolute
[relative drift](../benchmarks/performance/cross-platform/v0.5.0/drift.csv)
below 6.1e-8 for dry mass and 4.3e-7 for total water, including surface rain.

In [separate stability runs](../benchmarks/performance/cross-platform/v0.5.0/stability.csv)
the sedimentation Courant check failed at steps 3,208–3,217 with a 0.5 s
step and 6,412–6,425 with a 0.25 s step. Both ranges correspond to roughly
1,600 simulated seconds. The CSV records the last step before the check failed.
The check rejects non-finite values as well as a maximum at or above 0.75.
See the [stage trace](#weather-instability) for the first failure.

### Weather instability

The first non-finite stage output is **Exner pressure** (`pi`). The earlier
warning is a growing horizontal wind at two opposing faces of the warm
bubble. A separate NumPy Float64 solver reproduces the failure without
calling TE. Precision affects the trajectory and the first failing stage.

The [#203 traces](../benchmarks/performance/cross-platform/weather-instability/README.md)
start from identical Float32 fields on a 16³ grid with 0.5 s steps. The
first crossing of 40 m/s is a diagnostic marker. The next column reports
the first loss of positive density or potential temperature, using one-based
steps and zero-based (z, y, x) indices.

| Execution | First speed marker | First invalid state | Cell |
| --- | --- | --- | --- |
| M4 Pro CPU and black CPU | u at 3,079 RK3 | 3,215 RK3, density −0.197 kg/m³ | (6, 7, 7) |
| M4 Pro Metal | v at 3,070 RK2 | 3,208 RK1, density −0.149 kg/m³ | (6, 7, 7) |
| black CUDA | v at 3,081 RK2 | 3,217 RK1, potential temperature −200 K | (6, 7, 7) |
| NumPy Float64 | u and v at 3,084 RK2 | 3,217 RK2, potential temperature −3,135 K | (7, 7, 7) |

At step 3,000 on the Mac CPU, three adjacent u faces are +5.26, +25.95
and −25.95 m/s. Centered self-advection `−u (right − left) / (2 dx)`
adds +0.405 m/s² at the middle face, accelerating it into the opposing
flow. The total acceleration is +0.225 m/s². By step 3,200 the same term
adds +46.67 m/s². The upwind term at step 3,000 gives −0.537 m/s².

The mass update subtracts the divergence of mass flux times the stage
interval from the starting density. The heat update divides transported
heat by the new density. Once either density or potential temperature
becomes negative here, the gas ratio in the equation of state becomes
negative. TE starts the fractional power with a square root and produces
NaN. On paths where temperature fails first, density also turns negative
in the next stage. The rain fall speed uses `sqrt(surface_density / density)`.
The resulting NaN triggers the Courant check in all five runs.

Two controls separate arithmetic error from the model's response.

* Recompute each stage in Float64 using its actual TE inputs. Across the
  sampled steps through 3,201, maximum absolute differences were below
  6e-8 kg/m³ in density, 6.3e-5 K in potential temperature, 4.2e-5 m/s
  in velocity and 2.2e-7 in Exner pressure. From the same step 3,214
  checkpoint all four TE runs and their local references produced
  non-finite Exner pressure at exactly the same four cells in RK3.
* Restart all five trajectories at Mac CPU step 3,000. All lose positive
  density at (6, 7, 7) in step 3,215 RK3. Change only horizontal self-advection
  of u and v to donor-cell differencing and all reach step 3,600 with
  peak absolute vertical speed near 15.69 m/s.

This isolates an amplifying stencil in the example. The intervention adds
numerical diffusion. It does not establish accuracy over a complete run
or resolve the 48 earlier tolerance misses. The default scheme and release
limits remain unchanged.

### Release test coverage

The serial release workspace suites passed 303 tests on macOS and 257 on
Linux, with 89 and 164 ignored respectively. Separate runs passed 42 tests
in the Metal-enabled tensor-engine crate and 168 tests across tensor-engine,
tensor-engine-cuda and tensor-engine-llm with CUDA enabled. The latter used
an exported Granite Q8_0 model and excluded the AMD-only Granite test. The
suites overlap. The independent 40-step Float64 wind reference passed on
all four paths. Weather dynamics passed four tests on Mac and three on Linux,
where the Metal-only test was skipped.

### Reproduce the long runs

Use the same checkout and a fresh `target/long` on each host. The Mac used
Rust 1.100.0, Python 3.13.15 and NumPy 2.6.0. Linux used Rust 1.100.0-nightly
(e7769602a), Python 3.14.4 and NumPy 2.5.2. Generate inputs once. Set
`REMOTE` to the Linux checkout. The [driver](../benchmarks/performance/cross-platform/simulations.py)
keeps the short runs separate when `TE_LONG` is unset.

```bash
export TE_LONG=1
dir=benchmarks/performance/cross-platform
cargo build --release --locked -p tensor-engine --features metal
python3 "$dir/simulations.py" fixtures
ssh black "cd $REMOTE && mkdir -p target/long && cargo build --release --locked -p tensor-engine --features cuda"
scp target/long/{initial.bin,initial.npz,sampled.te} "black:$REMOTE/target/long/"
```

Run on both hosts from the project root, with the same environment variables.

```bash
export TE_LONG=1
dir=benchmarks/performance/cross-platform
python3 "$dir/simulations.py" measure
python3 "$dir/simulation_placement.py"
python3 "$dir/simulations.py" stability 0.5
python3 "$dir/simulations.py" stability 0.25
```

Collect the Linux snapshots on the Mac. The comparison writes all errors
before returning a nonzero status for any tolerance violation.

```bash
scp "black:$REMOTE/target/long/black-*" target/long/
TE_LONG=1 python3 benchmarks/performance/cross-platform/simulations.py compare
```

## Graph transformations

The [Float32 fixtures](../tensor-engine/tests/common/transforms.rs) use
1, 3, 4, 5 and 9 logical rows. Each row contains a 7×31, 8×32, 9×33 or
13×33 matrix. The last shape uses a shared permutation matrix. An independent
calculation checks the unpartitioned CPU result, including a Float64 sum.
The tests compare four output slots in order, including two different branches
of the same shape and one repeated output. Only the reduction allows a
difference, up to `1e-5 * (1 + abs(reference))`.

[CPU tests](../tensor-engine/tests/transforms.rs) split batches at 1, 2 and
4 rows and reuse packed inputs. [Hardware tests](../tensor-engine/tests/gpu_graph.rs)
verify the session profile for every call. Fusion replaces Add, Mul and
ReduceSum with one operation, reducing five GPU operations to three. For
5 and 9 rows, the tests also rebuild the fused plan for the short final batch.

A separate streaming test sets budgets for four logical rows or four or
five lines within each row. It records GPU submissions for every tile. At
each budget it first allows all operations on the GPU, then disables GPU
ReduceSum in the test adapter to force a CPU reduction. For example, 9 rows
of 13×33 at 6,088 bytes produce 36 tiles. The GPU executes 180 operations
in the first run and 144 in the second, with 36 reductions on CPU. These
are runtime operations, not hardware kernel launch counts.

### Results on Apple M4 Pro and Linux RTX 4070 Ti SUPER

Each host passed 243 comparisons against its own unpartitioned CPU.
Comparing 1,016,104 corresponding output elements between hosts gave the
same error bounds. There were no row or output permutations.

| Execution | Cases per host | Metal host max absolute error | Metal host max relative error | CUDA host max absolute error |
| --- | ---: | ---: | ---: | ---: |
| CPU row partitions and packed inputs | 75 | 0 | 0 | 0 |
| GPU without fusion | 20 | 0 | 0 | 0 |
| GPU with fusion | 28 | 4.883e-4 | 2.454e-7 | 0 |
| GPU streaming | 60 | 0 | 0 | 0 |
| GPU streaming with CPU reduction | 60 | 0 | 0 | 0 |

Run from the workspace root. Use a fresh output directory on each host.
The tests also run without `TE_TRANSFORM_DIR` when no snapshot is needed.

```sh
# Apple silicon
mkdir -p target/m4
TE_TRANSFORM_DIR="$PWD/target/m4" cargo test --locked --release -p tensor-engine \
  --test gpu_graph --test transforms -- --nocapture --test-threads=1

# Linux with CUDA
mkdir -p target/black
TE_TRANSFORM_DIR="$PWD/target/black" cargo test --locked --release -p tensor-engine \
  --features cuda --test gpu_graph --test transforms -- --include-ignored --nocapture --test-threads=1

# After copying both snapshots to one machine
python3 ci/compare_transforms.py target/m4 target/black
```

## CPU operator comparison

The [CPU test](../tensor-engine-runtime/tests/cross_arch.rs) runs every
generic graph operator in isolation, including the internal wide partial sum
from the reduction planner. It shares fixtures with the accelerator tests.
Each report records two logical rows, the expression, input descriptors,
constant flags, input bytes, output descriptor and output bytes. The reports
use little-endian data. Compare builds of the same revision.

Linux CI publishes `cpu-report-aarch64` and `cpu-report-x86_64`. To compare
Apple silicon with both, download those artifacts into the workspace root
and run the following commands.

```sh
TE_CPU_REPORT="$PWD/mac.tsv" cargo test --release --locked -p tensor-engine-runtime --test cross_arch
python3 ci/cross_arch.py mac.tsv aarch64.tsv
python3 ci/cross_arch.py mac.tsv x86_64.tsv
python3 -B ci/test_cross_arch.py mac.tsv
```

The comparator requires identical inputs, shapes, types, encodings, integers,
Q8_0 blocks and zero signs. When +0 and -0 tie, CPU minimum returns -0
and maximum returns +0, including reductions and cumulative operations. NaNs must occur at the same positions. Infinity
signs must agree. For finite outputs, the absolute difference must be at most
`tolerance * (1 + max(abs(a), abs(b)))` with 1e-5 for Float32 and 1e-12 for
Float64. The report includes the maximum absolute and relative differences.
Python integers independently verify saturation after addition, multiplication,
matrix products and sums, and both halves of wide partial sums for all eight
integer types. The final command injects faults to test the comparator.

## ARM64 matrix kernels

For v0.5.0, run the CPU test on Apple silicon or Linux ARM64 from the
workspace root. The Linux profiles additionally require `qemu-user`.

```sh
bash ci/arm64-kernels.sh native
# Linux ARM64 only
bash ci/arm64-kernels.sh cortex-a53
bash ci/arm64-kernels.sh max
```

The [test](../tensor-engine-cpu/src/arm64.rs) calls the public CPU
`matmul` entry point in three modes. The test-only mask can disable
features on the current thread. It cannot enable unsupported instructions.
Probes record the floating-point vector multiply-add, signed dot product
and portable multiplication paths. Production builds omit the probes
and masks. Portable identifies the Rust implementation, which the compiler
may itself vectorize.

| Test mode | Float32 and Float64 | Int8 and Q8_0 |
| --- | --- | --- |
| Native with DotProd | NEON | NeonDot with Portable for short column tails |
| Native without DotProd or DotProd masked | NEON | Portable |
| Portable only | Portable | Portable |

Use one and 43 logical rows with 17 output columns. This exercises direct
and packed byte products, including a final partial column group. The inner
dimension is 64 for Q8_0, 65 for floating point, and both for Int8. Each
activation block has magnitude 127 at its first element, making quantization
exact. The Q8_0 weights alternate scales 1 and −0.5. An independent integer
sum gives the exact answer for all 3,740 outputs per mode. Every case must
match both the expected execution paths and the reference values.

The Linux ARM64 job runs the native test and reuses the release binary under
QEMU. Cortex-A53 must report DotProd absent and the max profile must report
it present. Download the `arm64-kernel-results` artifact for the revision,
compiler, feature flags and per-case results. Local logs are in
`target/arm64/`. QEMU validates dispatch and arithmetic only.

## v0.4.0 cross-platform validation

The Mac and Linux CPUs returned identical values for all five graphs.
Metal and CUDA passed the same numerical checks and ran every profiled
step of these graphs on the GPU. The wider operator suite also exercises
CPU fallback. See [actual placement](backends.md#verified-graph-placement)
before choosing a backend.

These are pre-release results for source base `8b63db4` with the
validation harness in this change. They cover two physical machines.

| Host | CPU | GPU | System and tools |
| --- | --- | --- | --- |
| Mac | Apple M4 Pro | Apple M4 Pro, Metal | macOS 27.0.1 arm64, Rust 1.100.0 |
| black | Intel Core i7-14700KF | RTX 4070 Ti SUPER, 16 GB | Linux x86_64, Rust 1.92.0, CUDA 13.1, driver 595.112.07 |

## Same graphs on four backends

Times are median microseconds per call. Lower is faster. The last column
gives the largest absolute difference across all six backend pairs.

| Float32 workload | Mac CPU | Metal | Linux CPU | CUDA | GPU steps on each device | Max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 × 64 product, bias and ReLU | 11.54 | 434.88 | 7.19 | 39.99 | 4/4 | 1.79e-7 |
| 512 × 512 product, bias and ReLU | 3482.71 | 851.33 | 1676.22 | 307.46 | 4/4 | 1.91e-6 |
| D2Q9 cylinder, 448 × 240 | 1880.92 | 1392.29 | 5680.04 | 1545.61 | 193/193 | 0 |
| Moist dynamics, 16 × 32 × 32 | 1018.29 | 1440.17 | 1019.62 | 2370.15 | 571/571 | 6.10e-5 |
| Kessler warm rain, 16 × 32 × 32 | 497.50 | 737.50 | 512.07 | 1093.84 | 321/321 | 3.05e-5 |

On both hosts the CPU was faster for the small product and both weather
graphs. The GPU was faster for the larger product and cylinder. These
measurements include moving inputs and outputs for one call. Reusing
resident data or running a whole trajectory can change that balance.

- Generate inputs once and copy the same bytes to both hosts. Compare
  all Float32 outputs of the final timed call. All 30 comparisons passed
  with finite values and `abs(a - b) <= 1e-4 + 1e-5 * abs(b)`.
- The [wind tunnel](../examples/lbm/README.md) check covers one step
  and all 967,680 populations. The [weather](../examples/weather/README.md)
  checks cover the first RK3 stage and a separate physics step with
  nonzero cloud and rain. Long-term simulation accuracy is outside this test.
- Resolve the graph before timing. Use one logical row, one warm-up and
  11 measured calls to CPU `execute` or GPU `DeviceSession::execute`
  with a 256 MiB budget, no weight keys and no optional fusion. Count
  runtime steps in a separate profiled call. A step can launch several kernels.

Download the [Mac timings](../benchmarks/performance/cross-platform/mac.csv),
[Linux timings](../benchmarks/performance/cross-platform/black.csv) and
[pairwise errors](../benchmarks/performance/cross-platform/accuracy.csv).

## Coverage and limits

| Release-mode suite | Passed | Failed | Ignored |
| --- | ---: | ---: | ---: |
| Mac workspace including Metal | 276 | 0 | 4 |
| Linux workspace with default features | 249 | 0 | 80 |
| Linux workspace with CUDA and ignored tests enabled | 368 | 0 | 0 |
| Linux CUDA inference examples, separate run | 3 | 0 | 0 |

Workspace counts overlap and include host tests. The Mac skips four
documentation examples. The default Linux run skips hardware tests.
The CUDA run requires [packed `granite-q8_0-v1` weights](../tensor-engine-llm/README.md#resident-q8_0-weights) in `model/`
(`model.txt` and `weights.bin`). The older expanded format failed
the metadata check. The complete run passed after selecting the packed model.

- **Operator placement.** Each GPU reproduced the [238 saved cases](../benchmarks/performance/history/operator-coverage/placement.csv).
  Metal recorded 184 GPU steps, 44 CPU steps and 10 views. CUDA recorded
  224 GPU steps, 4 CPU steps and 10 views. Metal falls back for Float64
  arithmetic and conversions changing to or from Float64. In v0.4.0 both backends
  fell back for large top-k. See [the new placement results](#large-top-k).
- **Streaming.** All [192 tiled sums](../benchmarks/performance/cross-platform/tiles.csv)
  matched exactly across 32,771 elements, four budgets from 4 to 512 KiB,
  three positions and four types. The 12 Metal Float64 requests ran on
  the CPU. Peak bytes in the CSV describe runtime buffers.
- **Inference.** The small Granite test checks predictions, reset,
  weight reuse, a zero budget and recovery on both GPUs and a CPU
  fallback device. Only Linux CUDA ran the full packed model tests.
  One physical GPU cannot validate CUDA peer transfers.
- **Examples.** The Mac CPU also passed the wind tunnel step check
  and three weather dynamics tests through the C interface. The Python
  drivers select CUDA for GPU execution. The Metal results here use Rust.

## Reproduce

Use the same checkout on each host. Run the [fixture generator](../benchmarks/performance/cross-platform/fixtures.py)
once with Python 3.12 and NumPy on the Mac. Replace `REMOTE` with the
Linux checkout path. Use a fresh output directory for each run.

```bash
python3 benchmarks/performance/cross-platform/fixtures.py
cargo run --release --locked -p tensor-engine --example cross_platform
cargo run --release --locked -p tensor-engine --example tile_sum
cargo test --release --locked --workspace --no-fail-fast
cargo test --release --locked -p tensor-engine-metal --test types operator_coverage -- --nocapture
REMOTE=/path/to/tensor-engine
ssh black "mkdir -p $REMOTE/target/fixtures"
scp target/fixtures/*.{te,txt,bin} "black:$REMOTE/target/fixtures/"
```

On Linux, run from the checkout root with the CUDA toolkit on PATH.

```bash
cargo run --release --locked -p tensor-engine --features cuda --example cross_platform
cargo run --release --locked -p tensor-engine --features cuda --example tile_sum -- --include-cpu
cargo test --release --locked --workspace --no-fail-fast
cargo test --release --locked --workspace --features tensor-engine/cuda,tensor-engine-llm/cuda --no-fail-fast -- --include-ignored --test-threads=1
cargo test --release --locked -p tensor-engine-cuda --test types operator_coverage -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-llm --features cuda --examples --no-fail-fast -- --include-ignored --test-threads=1
```

Back on the Mac, collect Linux outputs and [compare all pairs](../benchmarks/performance/cross-platform/compare.py).

```bash
mkdir -p target/linux
scp "black:$REMOTE/target/fixtures/*.[01]" target/linux/
python3 benchmarks/performance/cross-platform/compare.py target/fixtures target/linux
```

## C simulation results

After v0.4.0, #179 added Metal to the C interface. The tables below use
the same two hosts as the Rust tests above. Both C99 and C++17 callers
built with the v0.4.0 header ran the new library on both GPUs.

| Host and backend | Wind tunnel, ms | Peak host / device bytes | Weather, ms | Peak host / device bytes |
| --- | ---: | ---: | ---: | ---: |
| Mac CPU | 128.72 | 57,507,840 / 0 | 1,640.25 | 425,992 / 0 |
| Mac Metal | 149.64 | 56,623,104 / 4,227,076 | 6,137.38 | 49,152 / 507,908 |
| Linux CPU | 158.77 | 57,507,840 / 0 | 2,150.59 | 425,992 / 0 |
| Linux CUDA | 55.04 | 56,623,104 / 4,521,984 | 3,169.71 | 49,152 / 524,288 |

**Wind tunnel.** One `te_model_run` advances a 256 × 96 cylinder domain
at Reynolds number 100 for 256 D2Q9 steps. The loop collects every eighth
state. All four runs returned identical values for all nine populations
at all 32 checkpoints. CUDA took 35% of the Linux CPU time. Metal took
16% longer than the Mac CPU. Times are medians of ten calls after one
warm-up, including collection and excluding the final caller read.

**Weather.** A 16 × 16 × 16 warm bubble evolves for 1,200 half-second
steps. Each step makes four host-buffer calls to `te_model_execute`
for three Runge–Kutta stages and warm rain. Times are medians of three
runs including Python stepping and checkpoint copies, excluding setup
and file writes. Both CPUs finished faster than their GPUs on this grid.
Both GPU paths used device memory in every stage.

All six backend pairs passed the [existing field tolerances](../examples/weather/compare.py)
at steps 600 and 1,200. The largest difference in vertical velocity was
0.00834 m/s or less. Accumulated rainfall differed by at most 0.00000112 mm.
Before dense Metal operations used the same floating-point settings as
strided operations, the final Metal versus Mac CPU differences reached
0.02567 m/s for vertical velocity and 1.87e-6 kg/kg for rainwater.
Both exceeded the original limits of 0.02 m/s and 1e-6 kg/kg.

Peaks are the largest [TE working memory](../tensor-engine/docs/c-api.md#measure-memory)
values per space across calls. They exclude application arrays, cached
weights, unused pooled allocations and driver overhead. On Apple silicon
the two columns describe logical uses of unified memory. Collected wind
states alone account for about 27 MiB before copying into the final tensor.

See [individual trials](../benchmarks/performance/cross-platform/simulation-times.csv)
and [312 comparisons](../benchmarks/performance/cross-platform/simulation-errors.csv).

### Reproduce the C simulations

Use matching checkouts, Python with NumPy, a C compiler and the
[simulation driver](../benchmarks/performance/cross-platform/simulations.py).
On the Mac set `REMOTE` to the checkout on black and run from the project root.

```sh
REMOTE=/path/to/tensor-engine
driver=benchmarks/performance/cross-platform/simulations.py
cargo build --release --locked -p tensor-engine --features metal
python3 "$driver" fixtures
python3 "$driver" measure
ssh black "cd $REMOTE && mkdir -p target/simulations && cargo build --release --locked -p tensor-engine --features cuda"
scp target/simulations/initial.bin target/simulations/initial.npz target/simulations/sampled.te "black:$REMOTE/target/simulations/"
ssh black "cd $REMOTE && python3 $driver measure"
scp "black:$REMOTE/target/simulations/black-*" target/simulations/
python3 "$driver" compare
```

The comparison writes `times.csv` and `errors.csv` under `target/simulations`.

## Metal transpose

On the M4 Pro, a strict device graph applied nine successive Float32
matrix transposes. The odd count leaves a transposed result, checked
element by element. Times include graph planning, dispatch and GPU
completion. The input upload and final readback are outside the timer.
Both variants reported zero host transfers during execution and identical
planned peak bytes. The plan counts inputs
through their last graph use. It excludes references held outside the graph
and Metal allocator overhead.

| Logical rows | Matrix | Strided ms | Tiled ms | Time saved | Planned peak bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 512 × 512 | 0.479 | 0.296 | 38.1% | 2,097,152 |
| 1 | 2,048 × 2,048 | 2.535 | 1.736 | 31.5% | 33,554,432 |
| 1 | 1,023 × 2,049 | 1.106 | 0.621 | 43.8% | 16,769,016 |
| 16 | 128 × 512 | 0.849 | 0.471 | 44.6% | 8,388,608 |
| 1 | 4,096 × 256 | 0.690 | 0.416 | 39.7% | 8,388,608 |
| 1 | 256 × 4,096 | 0.693 | 0.423 | 38.9% | 8,388,608 |

The [samples](../benchmarks/performance/cross-platform/metal-transpose.csv)
store sorted nanoseconds per process after two warmups. Each median
combines 11 samples from each of four processes, reversing the binary
order each pair. To repeat on both revisions, also copy the benchmark
in tensor-engine-metal/tests/types.rs to the f76079d baseline.

```sh
cargo test --release --locked -p tensor-engine-metal --test types transpose_benchmark -- --ignored --nocapture
```

The separate tiled_permutations_preserve_every_bit test compares all ten
types against CPU results, including 31-, 32- and 33-element boundaries,
partial tiles, multiple logical rows and a four-axis permutation.

## Fusing transpose with MatMul on Metal

On the M4 Pro, the fused Float32 product removed every requested
transpose buffer in 36 resident cases. Median latency decreased in 29
cases. Across the 36 relative changes the median saving was 4.99%.
At 32 rows, transposing both operands for the 63 × 257 × 129 case
took 14.57% longer while saving 40.46% of live tensor bytes. The
selector recognizes layouts and has no latency model for this tradeoff.

The [complete comparison](../benchmarks/performance/cross-platform/metal-transpose-product-summary.csv)
and [timings](../benchmarks/performance/cross-platform/metal-transpose-product.csv)
cover left (L), right (R) and both (LR) operands. Each row computes
a logical M × K matrix times a shared K × N matrix. The table gives
separate → fused values. Each launch pair counts TE compute dispatches
plus MPS matrix multiplication encodes. MPS internal dispatches are
opaque. A zero TE count with one MPS encode still runs on the GPU.

| Rows | M × K × N | Side | Median µs | TE + MPS | Peak live bytes |
| ---: | --- | --- | ---: | --- | ---: |
| 1 | 8 × 17 × 9 | R | 128.8 → 136.0 | 2 + 0 → 1 + 0 | 2,056 → 1,444 |
| 1 | 128 × 512 × 64 | LR | 208.5 → 193.4 | 2 + 1 → 0 + 1 | 819,200 → 425,984 |
| 8 | 32 × 128 × 64 | R | 198.7 → 181.9 | 1 + 1 → 0 + 1 | 262,144 → 229,376 |
| 8 | 63 × 257 × 129 | LR | 220.5 → 174.2 | 2 + 1 → 1 + 0 | 1,561,512 → 910,788 |
| 32 | 128 × 512 × 64 | L | 310.6 → 250.9 | 1 + 1 → 1 + 0 | 17,956,864 → 9,568,256 |
| 32 | 63 × 257 × 129 | LR | 256.9 → 294.4 | 2 + 1 → 1 + 0 | 5,450,376 → 3,245,316 |

The maximum absolute difference between the two Metal paths was
1.20e-7 or less. Against CPU the maximum was below 3.58e-7.
Each case uses the same executable with fusion disabled and enabled,
alternating order in four pairs. Each variant has three warmups per
pair followed by 21 samples. Medians pool the 84 timed runs. Timings
include planning and GPU completion. Inputs are already resident and
only the final output is read back outside the timer. TE tracks the peak
bytes of live graph tensors, including inputs and output. Allocator
slack, threadgroup memory and MPS private storage are outside this metric.

Run on macOS with an Apple silicon GPU.

```sh
cargo test --release --locked -p tensor-engine-metal --test transpose_product measure -- --exact --ignored --nocapture
```

### Partial tiles in batched left transposes

The first #206 measurements above use 277ada6. In that revision a
single partial dimension switched the entire product from 32 × 32 to
16 × 16 tiles. At 63 × 257 × 129 each batch issued 36 tiles. Even
the final column required a 16-column product. The revised kernel
uses eight 32 × 32 tiles and two 32 × 8 strips. It groups batches at
the same output coordinates and stages both short K panels with one
SIMD-group barrier. Masked stores keep overlapping tiles from writing
the same element.

The [GPU command samples](../benchmarks/performance/cross-platform/metal-transpose-product-gpu-edges.csv)
isolate this switch using LR and 32 rows. At 64 × 256 × 128 the
original GPU median was 62.2 µs. Reducing M by one raised it to
105.2 µs. Aligning only K at 63 × 256 × 129 still took 111.0 µs.
At 63 × 257 × 129 the revision reduced GPU time from 113.7 to
68.6 µs. These are separate profiling runs. The unchanged full-tile
control varied from 62.2 to 77.5 µs, so the timings cannot establish
an exact contribution for each change.

The [follow-up timings](../benchmarks/performance/cross-platform/metal-transpose-product-edges.csv)
use the same wall-clock protocol for the four affected cases at
63 × 257 × 129. Changes are relative to the saved fused medians.
The last column is a paired control measured alongside the revision.

| Rows | Side | Saved separate µs | Saved fused µs | Revised fused µs | Change | Paired separate µs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | L | 215.1 | 193.4 | 170.9 | −11.60% | 207.0 |
| 8 | LR | 220.5 | 174.2 | 177.7 | +1.99% | 199.4 |
| 32 | L | 273.7 | 305.3 | 194.4 | −36.33% | 251.7 |
| 32 | LR | 256.9 | 294.4 | 205.6 | −30.14% | 265.4 |

All four fused results matched both the CPU and separate Metal outputs
exactly. Each used one TE dispatch and the same peak live tensor bytes
as before. For LR at 32 rows this preserves the 40.46% saving. On-chip
scratch per threadgroup grew from 2 KiB to 16 KiB for wide partial
tiles and 8 KiB for small partial tiles. Complete 32 × 32 tiles with
aligned K retain their original scratch-free path.

Run the GPU command test on both revisions using the updated test file.
Discard three warmups in each group of 24 GPU intervals.

```sh
cargo test --release --locked -p tensor-engine-metal --test transpose_product -- --exact measure_edges --ignored --nocapture
TE_METAL_TIMELINE=1 cargo test --release --locked -p tensor-engine-metal --test transpose_product -- --exact profile_edges --ignored --nocapture
```

## Metal fusion on the M4 Pro

The #180 build reused the saved inputs and #179 outputs from the
[C simulations](#c-simulation-results). Only Metal ran again. The absolute
difference was zero for every wind population at 32 checkpoints and every
weather field at steps 600 and 1,200. The updated Metal outputs also passed
the original 312 comparisons against the saved CPU and CUDA runs.

| Workload | Median ms, #179 → #180 | Time saved | Metal dispatches per run | Peak host bytes | Peak device bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wind | 149.64 → 58.20 | 61.11% | 36,864 → 5,888 | 56,623,104 | 4,227,076 → 4,521,984 |
| Weather | 6,137.38 → 2,711.56 | 55.82% | 1,874,400 → 501,600 | 49,152 | 507,908 → 524,288 |

The Mac CPU medians were 128.72 ms and 1,640.25 ms respectively.
Metal now finishes the wind loop sooner. The CPU remains faster for
the 16³ weather grid. Wind excludes the warm-up loop. Each weather
trial loads fresh models and includes lazy shader compilation in the first
step. The three weather times were 3.057, 2.611 and 2.712 seconds.

Fusion can keep more input tensors live together. Peak device working
bytes grew by 6.98% for wind and 3.22% for weather. These peaks exclude
compiled pipelines, driver allocations and pooled memory. A separate
[three-row test](../tensor-engine-metal/tests/expression.rs) showed this
trade-off for a 17 × 35 weight matrix. Fusing bias and sigmoid, SiLU or
square reduced six, seven or three dispatches respectively to one. Keeping
the 35-element bias live during the product raised the peak from 3,004
to 3,144 bytes.

The [saved #179 dispatch counts](../benchmarks/performance/cross-platform/metal-179-dispatches.csv)
and [new trace](../benchmarks/performance/cross-platform/metal-fused-dispatches.txt)
count calls to the Metal compute dispatch helpers. Wind went from 144
to 23 per step. Each Runge–Kutta stage went from 432 to 127 and physics
from 266 to 37. Counts exclude internal Metal Performance Shaders commands.
See [raw timings](../benchmarks/performance/cross-platform/metal-fused-times.csv)
and the [comparison](../benchmarks/performance/cross-platform/metal-fusion.csv).

### Repeat the Metal comparison

Preserve the #179 files `mac-metal.bin` and `mac-metal.npz` in a separate
directory before running the new code. Keep the original fixture files
in `target/simulations`. The [comparison script](../benchmarks/performance/cross-platform/metal_fusion.py)
uses committed #179 times and counters and reads the numerical outputs
from both directories.

```sh
cargo build --release --locked -p tensor-engine --features metal
scripts=benchmarks/performance/cross-platform
TE_METAL_TRACE=1 python3 "$scripts/simulations.py" measure metal 2>target/metal-trace.log
python3 "$scripts/metal_fusion.py" target/baseline179 target/simulations target/metal-trace.log
```

## Metal plan reuse and resident weather fields

On the same M4 Pro, #181 reused the #180 fixtures, saved outputs and
[timings](../benchmarks/performance/cross-platform/metal-fused-times.csv).
All 32 wind checkpoints and the ten weather fields at steps 600 and 1,200
matched bit for bit. The 312 pairwise checks including the saved CPU
and CUDA trajectories also passed.

| Trajectory | #180 median | #181 median | Time saved | Dispatches in either version |
| --- | ---: | ---: | ---: | ---: |
| Wind, 256 steps | 58.20 ms | 55.27 ms | 5.04% | 5,888 |
| Weather, 1,200 steps | 2,711.56 ms | 2,172.18 ms | 19.89% | 501,600 |

The ten warm wind timings ranged from 56.60–67.08 ms in #180 and
54.24–61.58 ms in #181. Their overlap makes the small median gain
less conclusive. The three fresh weather runs took 2.172, 2.235 and
2.025 seconds. Weather measures plan reuse and residency together.
The saved Mac CPU median of 1.640 seconds remains faster on this 16³ grid.

| Trajectory | Upload bytes | Readback bytes | Peak live Metal graph bytes | Peak TE call host / device bytes |
| --- | ---: | ---: | ---: | ---: |
| Wind, both | 884,736 | 28,311,552 | 5,406,756 | 56,623,104 / 4,521,984 |
| Weather #180 | 1,474,887,680 | 648,806,400 | 851,968 | 49,152 / 524,288 |
| Weather #181 | 1,196,032 | 21,757,952 | 1,409,024 | 0 / 524,288 |

Metal uses unified memory. Transfers count explicit graph payload copies
at upload and readback, excluding shader arguments and internal GPU traffic.
Wind already kept loop state resident. Its warm runs exclude the first
884,772 bytes of shared inputs. Weather copied 98.92% fewer bytes.
Live graph storage grew by 544 KiB because all four models keep shared
inputs and intermediate results can survive a call. The live peak counts
logical bytes of active Metal buffers, including weights and returned
tensors. The call peak comes from `te_last_call_memory` and excludes
caller-owned tensors. Neither includes unused pool capacity, compiled
pipelines, driver allocations or Python arrays. Zero host scratch does
not imply zero host memory use.

The Metal C adapter caches one plan per model. The runtime rebinds
fusion, storage and last-use tables to the current resolved graph and
validates new inputs. It checks graph identity, descriptors, row count,
constant flags, output residency, conversion support and budget. Device
buffers and weight validity are checked on each call. Changing the
available budget as other models load weights accounts for the early
rebuilds. Wind reused 2,815 of 2,816 plans including warm-up. Weather
reused 4,793 of 4,800 per trajectory. Calls still wait for completion.

### Reproduce the residency comparison

The [#180 memory trace](../benchmarks/performance/cross-platform/metal-180-memory.txt)
adds the missing copy and live-byte counters to revision `99631fe`.
It uses the same Metal pool instrumentation as #181 and verifies the
trajectory against the saved outputs. The [#181 trace](../benchmarks/performance/cross-platform/metal-resident-trace.txt)
reports per-model dispatches and plan hits. The device counters are
cumulative across models, so take one snapshot per trajectory.
See the [raw times](../benchmarks/performance/cross-platform/metal-resident-times.csv)
and [comparison](../benchmarks/performance/cross-platform/metal-residency.csv).

Preserve the #180 `mac-metal.bin` and `mac-metal.npz` in
`target/baseline180` before measuring with the same fixtures.

```sh
cargo build --release --locked -p tensor-engine --features metal
scripts=benchmarks/performance/cross-platform
TE_METAL_TRACE=1 python3 "$scripts/simulations.py" measure metal 2>target/trace181.log
python3 "$scripts/metal_residency.py" target/baseline180 target/simulations target/trace181.log
```

## Metal transfer overlap

On the M4 Pro, #182 matched #181 bit for bit at all 32 wind checkpoints
and for all 20 weather arrays. The other backends' saved results passed
the same 312 pairwise checks. The tables use the [saved #181 timings](../benchmarks/performance/cross-platform/metal-resident-times.csv)
and [new #182 timings](../benchmarks/performance/cross-platform/metal-overlap-times.csv).

| Trajectory | #181 median | #182 median | Time saved | #181 overlap | #182 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wind, 256 steps | 55.266 ms | 51.274 ms | 7.22% | 0.00% | 22.81% |
| Weather, 1,200 steps | 2,172.18 ms | 2,068.85 ms | 4.76% | 4.99% | 82.23% |

Both revisions copied the same bytes per trajectory and reached the
same peaks. As in [the previous measurement](#metal-plan-reuse-and-resident-weather-fields),
live storage counts the logical sizes of active Metal graph buffers.
Call peaks exclude the caller, pooled capacity and returned tensors.

| Trajectory | Upload bytes | Readback bytes | Peak live graph bytes | Peak call host / device bytes | Dispatches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wind | 884,736 | 28,311,552 | 5,406,756 | 56,623,104 / 4,521,984 | 5,888 |
| Weather | 1,196,032 | 21,757,952 | 1,409,024 | 0 / 524,288 | 501,600 |

Wind queues a checkpoint copy every eight steps. The following step
submits GPU work before the CPU copies the previous immutable result.
A fence protects the destination before a resize, cancellation or export.
The final checkpoint completes at export. Weather overlaps the Courant
field read with the next independent first Runge–Kutta stage. Its result
stays private until the preceding step passes validation. The last step
has no successor. Both paths retain synchronous completion at the API
boundary for existing callers.

### Interpreting the trace

Metal uses unified memory. Overlap is the intersection of host copy
intervals with GPU command-buffer execution intervals divided by the
union of host copy intervals. An upload includes obtaining or creating
the shared buffer. A readback measures the payload copy. Shader arguments,
host-only copies, queue wait time and command encoding are excluded.
The GPU intervals use Metal GPUStartTime and GPUEndTime on the same
uptime clock as the host. These intervals can include gaps within a
command buffer. The percentage measures how much transfer time coincides
with GPU work. It does not measure GPU utilization.

The [interval summary](../benchmarks/performance/cross-platform/metal-overlap.csv)
covers ten warm wind runs and one weather trajectory per revision. #181
had no saved intervals, so a separate diagnostic build of bbc53b0 added
only the timing probes. Its weather uploads already overlapped some GPU
work. Wind readback overlap increased from zero to 23.66% and weather
readback overlap from zero to 91.19%. Wind's initial upload precedes all
computation. Weather upload overlap fell from 35.42% to 27.91%.

Only 0.109 ms of copying per wind run and 2.872 ms per weather run
coincided with GPU computation in #182. These amounts cannot explain
the entire difference in median times. Both timing ranges overlap across
revisions. Treat the time differences as observations across separate
runs. The [device counters](../benchmarks/performance/cross-platform/metal-overlap-trace.txt)
come from timing runs with interval tracing disabled.

Recompute the percentages from the compressed traces with the
[interval analyzer](../benchmarks/performance/cross-platform/metal_overlap.py).

```sh
scripts=benchmarks/performance/cross-platform
python3 "$scripts/metal_overlap.py" "$scripts/metal-intervals" 181 182
```

For fresh timings, use the same fixtures and measurement command as
#181. In a separate run, set `TE_METAL_TIMELINE=1` to collect intervals
on stderr. Save the wind process output as `wind182.trace` and one
weather trajectory as `weather182.trace`. The analyzer accepts plain
text or gzip. Model release flushes the trace on the calling thread.

## Backend preflight

At #183, the [same C program](../tensor-engine/tests/c/preflight.c) ran against
the selected M4 Pro Metal device and the RTX 4070 Ti SUPER on black.
It inspected descriptors with null data pointers before supplying real
inputs. Each row below gives the execution order and upload / download
bytes including final exports for one 2 × 2 tensor.

| Graph | [Metal](../benchmarks/performance/cross-platform/preflight-metal.csv) | [CUDA](../benchmarks/performance/cross-platform/preflight-cuda.csv) |
| --- | --- | --- |
| Float64 transpose | GPU, 32 / 32 | GPU, 32 / 32 |
| Float64 transpose, add, transpose | GPU → CPU → GPU, 64 / 64 | GPU → GPU → GPU, 32 / 32 |
| Float32 → Float64 → Float32 | CPU → CPU, 0 / 0 | GPU → GPU, 16 / 16 |
| Float32 cube, fused | GPU, 16 / 16 | GPU, 16 / 16 |
| Float32 square, 32-byte budget | GPU, 16 / 16 | GPU, 16 / 16 |
| Float32 square, 31-byte budget | CPU, 0 / 0 | CPU, 0 / 0 |

The transpose preserved a NaN payload, negative zero, a subnormal and
negative infinity bit for bit. Every result and device peak matched the
fixture. CPU steps on Metal were required for arithmetic and conversions
involving Float64. The one-byte shortfall triggered a budget fallback on
both GPUs. Strict calls rejected all fallback cases with untouched outputs.

The [Rust hardware tests](../tensor-engine/tests/gpu_graph.rs) compared
the three-step plan with actual per-operation placement and transfers.
A separate branch with a late budget failure submitted zero kernels,
uploads and downloads in strict mode. Permissive execution matched
the predicted spill and reload counts. See [backend planning](backends.md#check-placement-before-execution)
for the supported execution mode.

## Large top-k

The [boundary results](../benchmarks/performance/cross-platform/top-k.csv)
cover 12 combinations of last-axis length and k. Each graph requests one
output, either values or UInt32 indices. We ran two logical rows with two
lines each under a 16 MiB budget. The CPU reference and device session
produced identical bytes in every case. Each profile contained one
operation, with zero rows assigned to CPU co-execution.

| Host | Input | GPU steps | CPU steps |
| --- | --- | ---: | ---: |
| M4 Pro, Metal | Float32 | 24 | 0 |
| M4 Pro, Metal | Float64 | 0 | 24 |
| black, RTX 4070 Ti SUPER, CUDA | Float32 | 24 | 0 |
| black, RTX 4070 Ti SUPER, CUDA | Float64 | 24 | 0 |

At length 2,049 and k = 65, both outputs ran on Metal for Float32
and on CUDA for both precisions. The test also exercises k = 64,
length 2,048, a one-element tail containing the maximum, a full sort,
and a length of 8,193. One line has identical values throughout.
Others contain ties across tiles, signed zeros, infinities, subnormals,
NaNs and two Float64 numbers that round to the same Float32.

The [238-case rerun](../benchmarks/performance/cross-platform/placement-184.csv)
moved four CPU steps to CUDA and two to Metal. Metal still uses the CPU
for Float64 top-k, including index outputs.

```sh
cargo test --release --locked -p tensor-engine-metal --test types large_top_k -- --nocapture
cargo test --release --locked -p tensor-engine-cuda --test types large_top_k -- --ignored --nocapture
```

## Metal column codecs

The [M4 Pro results](../benchmarks/performance/cross-platform/metal-codecs.csv)
compare each decoded byte with CPU output. The four summary fields match
both CPU reduction of the compressed block and reduction of the plain bytes.
The 334 original ClickHouse blocks also matched their saved hashes.

| Input | Blocks | Exact decode | Exact summary |
| --- | ---: | ---: | ---: |
| ClickHouse T64, byte and bit layouts | 316 | 316 | 316 |
| ClickHouse ALP and ALP-RD, including raw vectors | 18 | 18 | 18 |
| T64 with three leading bytes of an incomplete value | 88 | 88 | 88 |
| ALP with 1,023 values and varying decimal scales | 29 | 29 | 29 |
| ALP exceptions, including repeated positions and all-NaN vectors | 6 | 6 | 6 |

**Placement.** The CPU parses headers and validates lengths and exception
positions. Metal reconstructs the values, applies exceptions and computes
extrema and counts. For every nonempty block the test checked the change
in `Device::dispatch_count` and waited for command completion. Decoding
used one dispatch. Direct reduction used two, including the final merge,
without materializing a decoded column. Neither API falls back to CPU.
An empty block needs no dispatch. The tests also reject truncated payloads,
out-of-range exception positions and invalid dictionary indices.

**Precision.** Metal has no native double arithmetic. For decimal ALP,
every nonzero intermediate fits the normal range of binary64 and the
final magnitude fits the normal range of binary32. Metal rounds the
signed integer to 53 significant bits, multiplies 53-bit significands
using 32-bit limbs, and rounds the 106-bit product to nearest with ties
to even after each of the two scale operations. Float32 output gets a
final rounding to 24 bits. This implements the bounded ALP calculation.
The [software Float64 implementation](#software-float64-on-metal) extends
this approach to graph arithmetic.

Raw values, dictionary entries and exceptions retain their original bits,
including subnormals and NaN payloads. The reduction skips NaNs, orders
negative zero before positive zero and counts neither as nonzero.
T64 comparison uses the requested integer signedness without a float cast.

```sh
cargo test --release --locked -p tensor-engine-metal --test codec -- --nocapture --test-threads=1
```

## Software Float64 on Metal

The M4 Pro ran 36 cases across four square sizes. Every measured output
matched CPU bit for bit. CPU was faster in every case, including the
largest matrix product. See the [complete results](../benchmarks/performance/cross-platform/metal-f64.csv).

| Square MatMul | CPU ms | Metal ms | Upload | Download |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.006 | 0.309 | 16 KiB | 8 KiB |
| 128 | 0.185 | 2.031 | 256 KiB | 128 KiB |
| 256 | 1.324 | 4.318 | 1 MiB | 512 KiB |
| 512 | 10.283 | 19.286 | 4 MiB | 2 MiB |

For 512 × 512 inputs, addition, subtraction and multiplication each
took 68–69 µs on CPU and 309–311 µs on Metal. A row sum took 29 µs
on CPU and 426 µs on Metal. The sum uploaded 2 MiB and returned 4 KiB.
Multiplication followed by a row sum uploaded 4 MiB and returned 4 KiB,
keeping the intermediate product on device.

**Method.** One profiled warm-up checked placement and zero CPU rows.
The median of 11 alternating CPU and Metal calls includes host inputs,
synchronization and host outputs. Graph resolution and device creation
are outside the timer. CPU has zero device transfers. Metal counts logical
bytes copied through shared buffers on unified memory. These counts do
not measure physical memory traffic. The [C preflight rerun](../benchmarks/performance/cross-platform/preflight-metal-186.csv)
kept transpose → add → transpose on GPU. Upload and download each fell
from 64 to 32 bytes compared with #183.

**Precision.** The shader aligns integer significands, tracks discarded bits
and rounds to nearest with ties to even. Matrix products retain all 106
product bits until addition to match the single rounding of CPU FMA.
Contiguous reductions use the CPU's lane order. The tests also compare
65,936 operand pairs per binary operation and 16,384 dot products
against `f64::mul_add`, including cancellation, overflow and subnormals.
The edge tests accept any NaN payload. Other CPUs can use different
accumulation orders. Float64 conversions, top-k and transcendental functions
still require CPU fallback on Metal.

```sh
cargo test --release --locked -p tensor-engine-metal --test double -- --include-ignored --nocapture --test-threads=1
```

## Automatic Float64 placement

The [51 cases](../benchmarks/performance/cross-platform/metal-f64-placement.csv)
record actual CPU (C) and Metal (G) steps in execution order. The first
36 reuse [#186](../benchmarks/performance/cross-platform/metal-f64.csv)
as the baseline. We measured the other 15 with both capacity-based and
automatic sessions because #186 has no matching graph or shape.

All 36 matched cases selected CPU and ran faster than the saved Metal
calls. Logical transfers fell from 49,729,792 bytes across one call per
case to zero. The median ratio of saved Metal time to automatic time was
22.28. This compares against forced GPU placement. The model uses the
saved CPU times for matching individual operations, so these shapes
are part of its calibration set.

| Graph | Baseline ms | Automatic ms | Automatic steps | Upload / download |
| --- | ---: | ---: | --- | --- |
| MatMul 128 × 128 × 128 | 2.031 | 0.177 | C | 0 / 0 |
| MatMul 256 × 256 × 256 | 4.318 | 1.567 | C | 0 / 0 |
| MatMul 512 × 512 × 512 | 19.286 | 10.325 | C | 0 / 0 |
| MatMul 96 × 384 × 192 | 1.614 | 0.594 | C | 0 / 0 |
| MatMul 768 × 128 × 256 | 3.748 | 1.947 | C | 0 / 0 |
| Branch and row sum, 512² | 0.549 | 0.242 | CCCC | 0 / 0 |
| Branch and row sum, 1024² | 1.270 | 1.066 | GGGC | 16 MiB / 8 MiB |
| Branch and row sum, 2048² | 3.628 | 3.625 | GGGG | 64 MiB / 16 KiB |

All six rectangular products moved to CPU. The two rectangular shapes
in the table were withheld from calibration. The branching graph computes
`(reduce_sum (mul (add x y) (sub x y)) 1)`. At 1024², downloading an
8 MiB intermediate instead of an 8 KiB result let the CPU perform the
row sum. The call took 16.1% less time. At 2048² the intermediate would
occupy 32 MiB, so all steps stayed on Metal.

Two of the nine additional compound graphs slowed down. Both retained
their original GPU placement. The 2048² three-step branch rose from
3.934 to 4.070 ms (+3.44%) and the 1024² five-step chain rose from
1.139 to 1.141 ms (+0.16%). These wall times include planning and
run-to-run variation. They do not isolate the cost of planning.

### Measure and reproduce

The [M4 Pro profile](../tensor-engine-metal/src/m4-pro-f64.csv) contains
82 operation samples, 11 directional copy pairs and one wait estimate.
Resident cost is the median time for eight queued dispatches followed by
completion, divided by eight. The additional synchronous wait is estimated
from a single scalar add minus its amortized time. Copies use idle shared
buffers. Transfers are logical bytes on unified memory.

The comparison uses a 512 MiB budget, one profiled call to inspect
placement and 11 timed calls after warm-up. Each median includes planning
and final host export. Unprofiled transfer totals must agree with the
profile. All outputs passed the CPU comparison within
`1e-12 × (1 + abs(reference))`.

```sh
cargo test --release --locked -p tensor-engine-metal --test placement compare -- --ignored --nocapture
cargo test --release --locked -p tensor-engine-metal --test placement calibrate -- --ignored --nocapture
```

The calibration command prints candidate rows prefixed with `cal,`.
It leaves the compiled profile unchanged. To update it, review the
measurements, remove the prefix and replace the rows below the CSV
header before rebuilding. Use the [runtime cost API](../tensor-engine-runtime/docs/memory-management.md#cost-based-placement)
for other machines.

## Resident Granite on Metal

On an Apple M4 Pro, Granite 3.1 1B A400M Instruct Q8_0 produced the same
greedy token IDs as the CPU graph in 68 of 68 comparisons. Each fresh
process ran one prompt followed by 16 single-token calls with fixed inputs
so that both engines saw identical prefixes. Times exclude loading and
compilation. These are single runs. The CPU graph uses the same GGUF
expanded to Float32. Metal reads signed codes and half scales directly,
with Float32 normalization, routing and accumulation.

| Prompt | Prefill CPU / Metal (tok/s) | Decode CPU / Metal (tok/s) | Peak CPU / Metal (GiB) | Metal input / output (bytes) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 21.94 / 361.67 | 13.84 / 77.36 | 4.991 / 1.419 | 844 / 68 |
| 128 | 28.24 / 587.81 | 12.95 / 67.88 | 5.024 / 1.436 | 2,404 / 68 |
| 512 | 29.17 / 478.44 | 12.85 / 51.32 | 5.149 / 1.507 | 8,644 / 68 |
| 1024 | 28.57 / 333.96 | 11.81 / 36.35 | 5.420 / 1.615 | 16,964 / 68 |

Peak is the process footprint from `/usr/bin/time -l`, including model
initialization. The exporter runs separately. The Metal buffer total in
the [raw results](../benchmarks/performance/cross-platform/metal-granite.csv)
is part of unified memory. Each process loads 1,420,500,160 weight bytes
into shared Metal buffers once. The table counts subsequent logical writes
of tokens, positions, last-row indices and page metadata, and reads of
predicted IDs. It excludes dispatch constants and driver traffic. CPU-only
runs have zero GPU transfers. Each Metal run issued 6,188 dispatches with
no CPU tensor operations or KV readback. Attention scans the entire causal
prefix, so longer contexts increase decode work.

The integration test mixes a decode with a new prompt, exhausts three pages,
cancels a request and retries with recycled storage. Predictions match
isolated requests. Cancellation takes effect between batches.

To reproduce, set `MODEL` to the GGUF with SHA-256
`087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8`.

```sh
benchmarks/performance/cross-platform/metal-granite.sh "$MODEL" > results.csv
uv run --with gguf tensor-engine-llm/examples/granite/export.py "$MODEL" granite-q8 --q8
GRANITE_Q8=granite-q8 cargo test --release -p tensor-engine-llm --features metal --test metal_granite -- --ignored
```
