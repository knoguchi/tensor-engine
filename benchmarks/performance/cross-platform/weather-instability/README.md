# Warm-bubble stability traces

See the [analysis](../../../../docs/validation.md#weather-instability).
These runs use develop 73a146e with the diagnostic scripts in this PR.
The Mac M4 Pro and Linux black (RTX 4070 Ti SUPER) use the same #202
initial.npz (SHA-256 ff2f05a8c7933793b9420cd12dbe2789984aae134183063335dd36148faed083).
The independent NumPy solver widens the rounded inputs. The diagnostic
reads every stage, so these files measure correctness only.

## Reproduce

Use Python with NumPy. On the Mac run the following from the repository root.

```sh
cargo build --release --locked -p tensor-engine --features metal
TE_LONG=1 python3 benchmarks/performance/cross-platform/simulations.py fixtures
mkdir -p target/203
cp target/long/initial.npz target/203/
cd examples/weather
./build.sh
python3 diagnose.py ../../target/203 cpu --save
python3 diagnose.py ../../target/203 metal
python3 diagnose.py ../../target/203 numpy64
```

Copy all NPZ files from target/203 to the same relative directory on black.
Build with `--features cuda`, run `./build.sh` in examples/weather and run
the same diagnostic for cpu and cuda without --save. Preserve the Mac
checkpoints for both. The example labels Linux runs as black.

## Read the files

Each events file traces the original run (initial), a common restart after
step 3,000 (restart), and the same restart with only horizontal self-advection
changed (donor). Samples use zero-based z, y, x. The three numeric columns
are value, aux1 and aux2, in order.

| Event | Numeric columns |
| --- | --- |
| peak, speed_N | Signed extreme velocity in m/s at a checkpoint or first absolute crossing per component |
| neighbors | Left, center and right face velocity in m/s along the component axis |
| accel | Centered and donor self-advection, then total centered acceleration in m/s² reconstructed in Float64 |
| nonpositive | Minimum of the named field at its first nonpositive stage |
| nonfinite | Reconstructed gas ratio, density and potential temperature at the first non-finite output cell |
| stop | Maximum sedimentation Courant number including NaN |

Each errors file starts one step from saved inputs at steps 0, 1,200,
2,400, 3,000, 3,100, 3,150, 3,200 and 3,214. The independent reference
uses the same RK base and resets to TE outputs before each next stage.
max_abs covers jointly finite cells. The remaining counts give TE and
reference non-finite cells and the size of the symmetric difference.
Exclude the last rain stage from accuracy comparisons because its inputs
already contain NaNs and maximum operations can handle NaNs differently.
