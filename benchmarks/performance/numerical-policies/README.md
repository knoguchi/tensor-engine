# Numerical policies across execution plans

A host-output graph can run the selected plan directly, use the
unpartitioned CPU graph, or check the selected plan against the CPU
reference. The checked policy applies the caller's absolute and relative
tolerances to every floating-point output, checks nonfinite values and
requires exact integer and block-storage results. It only publishes the
candidate outputs after every check passes.

## Measurement

Black, RTX 4070 Ti SUPER, logical P-core 8. The probe runs a Float32
matrix product with two outputs, a pointwise expression and an axis sum.
It exercises CPU, CUDA, mixed placement, output-axis tiling and
K-axis streaming. The normal CUDA plan is also measured with fusion.
The tight working budgets are 96 KiB for 129 × 256 × 384 and 384 KiB
for 1024 × 512 × 512. The probe asserts which paths actually execute.

The measured bound was `1e-4 + 1e-5 * abs(reference)`. Every checked
plan passed. The output with the largest absolute error differed by
`1.02997e-4` after output-axis tiling at 1024 rows. The largest relative
error was `9.30e-2` near zero, where the absolute term applies.
The deterministic policy matched the same-host CPU reference bit for bit.
All 12 ordinary plan/shape output fingerprints matched #276, and each
checked candidate matched its corresponding fast result.

[Plan trials](plans.csv) contain seven warm observations per shape
and mode in each process. The parent and candidate ran in old, new,
new, old order. `summarize.py` verifies the output fingerprints and
prints the medians. The candidate also ran in the exact same fast-only
schedule as the parent to isolate the timing comparison from the CPU
and verification calls in the policy sweep. In that [control](fast-control.csv),
changes ranged from −4.01% to +1.77% in median elapsed time.

| 1024 × 512 × 512 plan | Fast (ms) | Bounded (ms) | Deterministic (ms) | Max absolute error |
| --- | ---: | ---: | ---: | ---: |
| CPU | 4.175 | 9.641 | 4.213 | 0 |
| Separate CUDA operations | 0.544 | 5.943 | 4.208 | 0 |
| CUDA with fusion | 0.592 | 6.204 | 4.251 | 0 |
| Mixed CPU/CUDA | 4.064 | 8.897 | 4.186 | 0 |
| Output-axis tiles | 4.204 | 10.477 | 4.261 | 1.030e-4 |
| K-axis panels | 3.398 | 9.834 | 4.354 | 9.155e-5 |

The table reports the policy sweep, which interleaves calls through
each policy. Reference execution and host-output comparison account for
the extra cost of the bounded mode.

### CUDA C ABI

The [C probe](abi.c) confirmed ordinary, deterministic and bounded
execution. A zero error bound returned `TE_NUMERICAL_MISMATCH` and left
all 49,536 caller output elements unchanged. An invalid negative
tolerance failed device selection. See [probe output](abi.txt).

## Separation from known workload discrepancies

The [#263 archive](../../stress/v0.7.0/README.md) records 48 weather
comparisons outside tolerance at steps 1800 and 2400. The fresh black
CPU and CUDA wind and weather snapshots matched their archived files
byte for byte. This preserves the previously measured errors for
comparisons involving black. Mac snapshots were reused for historical
context. No weather tolerance was changed.

The 129 predicted Granite tokens matched the corresponding saved CPU,
CUDA direct and CUDA replay sequences. Both CUDA modes still differ
from the CPU at positions 11 and 110. These are the same differences as
#263. The numerical policy added here is for host outputs. The weather
resident pipeline and Granite inference were run as controls with
their usual execution policies.

[Archived comparison](legacy.csv) includes simulation counts and warm
elapsed times. CUDA weather took 5.982 s versus 5.285 s in the archived
measurement. In the [paired weather control](weather-control.csv) on
the same machine, the median was 5.975 s for #276 and 5.968 s for #277
(four runs each, −0.11%). The historical timing difference did not
recur between the two revisions. The current and archived snapshots
were identical.

## Reproduce

From the candidate source, build and pin the probe to a P core on black.

```sh
cargo build --release --locked -p tensor-engine-cuda --example numerical_policies
benchmarks/performance/on-black target/release/examples/numerical_policies
```

Copy the example to a disposable checkout of #276. Compile the control
with `cargo rustc --release --locked -p tensor-engine-cuda --example numerical_policies -- --cfg te_numerics_baseline`.
Use `--fast-only` on both executables for the equal-schedule timing run.
For the C probe, build the CUDA static library and link `abi.c` against it.

For the archived comparisons, reuse the #263 packed Granite files and
long simulation fixtures, run the CPU/CUDA long simulations and Granite
128 continuation, and pass the two benchmark roots to `legacy.py`. For the
matched CUDA timing control, build the weather bridge in each revision,
then run `weather-control.py` from its repository root with the same
saved `initial.npz` and CPU affinity.
