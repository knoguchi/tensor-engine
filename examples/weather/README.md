# A warm bubble in Tensor Engine

Run a three-dimensional convection experiment with no radar input. A warm, moist
bubble rises in an initially still atmosphere. Pressure gradients accelerate the
air. As the water vapor condenses, latent heating changes the buoyancy. Cloud
water turns into rain that can fall to the ground or evaporate.

This is an idealized stress test. Only the warm-rain physics has a direct
comparison with upstream WRF. The dynamics solver is a simplified implementation
inspired by chapters 2 and 3 of the [ARW technical note](https://www2.mmm.ucar.edu/wrf/users/docs/technote/v4_technote.pdf).
Do not use this experiment for weather forecasts.

## Run without a database

On Linux, install Python 3.12 with NumPy, a C compiler and Rust. For the optional
reference check, install gfortran, curl and sha256sum. Start at the repository root.
Omit the CUDA feature and GPU commands for CPU-only machines.

On macOS build with `--features metal`, then run `./build.sh` from
`examples/weather`. With NumPy installed, run the two 1,200-step commands
below, saving the GPU output as `metal.npz`. Run `python compare.py metal.npz`
to apply the same tolerances. The Fortran reference is optional.

```sh
cargo build --locked --release -p tensor-engine --features cuda
cd examples/weather
./build.sh reference
python verify.py
python verify.py --gpu
python -m unittest test_dynamics
python run.py --steps 1200 --save cpu.npz
python run.py --gpu --steps 1200 --save cuda.npz
python compare.py
python run.py --gpu --shape 16 256 256 --steps 1200
```

Plain `./build.sh` skips the reference download and builds only the small C ABI
bridge. The reference option checks the SHA-256 of the original
[WRF v4.6.1 Kessler routine](https://github.com/wrf-model/WRF/blob/v4.6.1/phys/module_mp_kessler.F)
before compiling it with [the test driver](reference.f90).

[Python](run.py) constructs the initial conditions, schedules four TE calls
per step, checks bounds and logs diagnostics. [The graph generator](graph.py)
emits the same Float32 tensor expressions for both backends. Each field is
flattened in Z, Y, X order. UInt32 gather maps give each cell its six neighbors.
The standalone runner binds maps as shared tensors. CPU and CUDA exchange
state through host arrays. On Metal, the runner also binds immutable background
fields and boundary masks as shared inputs. Each call to `te_model_run`
passes opaque tensors to the next stage. The original fields remain available
to all three Runge–Kutta stages. Physics returns the next step's state.
Python reads the Courant field every step, checks the state every 100 steps
and reads fields requested by observers or the final result. Observers
should treat the fields as read-only and copy values they want to keep.

On Metal the first Runge–Kutta stage of the next step can run while the
CPU copies the current Courant field. The bridge waits on the readback
fence even if the graph fails. The runner checks the current step before it
publishes any new state. Pass `overlap=False` to `simulate` for serial
checks with resident fields. See [transfer measurements](../../docs/validation.md#metal-transfer-overlap).

Pass `resident=False` to `simulate` for the host-buffer path. After rebuilding
the bridge, run `TE_TEST_METAL=1 python -m unittest test_dynamics` to compare
both paths. See [Metal measurements](../../docs/validation.md#metal-plan-reuse-and-resident-weather-fields)
for copy counts and the memory cost of retaining results.

## Numerical model

- [Dynamics](dynamics.py) uses a staggered C grid, periodic horizontal
  boundaries and impermeable vertical boundaries. Cell spacing is 1 km
  horizontally and 500 m vertically. The bubble adds up to 3 K in potential
  temperature and 7 g/kg of vapor at fixed initial pressure.
- The dry-air density and virtual potential temperature determine the pressure
  through the ideal gas law. The solver subtracts a hydrostatic reference
  column from the vertical pressure and gravitational forces. It advances
  density and density-weighted scalars in flux form, with centered heat fluxes
  and first-order upwind transport of water. Face velocities use centered
  advection. The three Runge–Kutta increments use one third, one half and all
  of the 0.5 s step, each relative to the same initial state.
- [Kessler physics](kessler.py) applies sedimentation, autoconversion,
  accretion, saturation adjustment, evaporation and latent heating once per
  step. Mixing ratios are kg/kg of dry air. Accumulated surface precipitation
  is in mm, stored only in the lowest layer. The saved Exner function is
  the one supplied to microphysics before latent heating. Pressure is
  recomputed in the next dynamics call.
- The experiment uses uniform layer thickness and rejects sedimentation
  Courant numbers at or above 0.75. WRF can subcycle sedimentation. Fractional
  powers use nested square roots with exponents rounded to 26 binary places.
  The demo has no terrain-following mass coordinate, acoustic time splitting,
  rotation, ice, radiation, land model, turbulence scheme or data assimilation.
  It uses a fixed time step and a shallow idealized sounding. Other initial
  conditions can be unstable.

## Replay in ClickHouse

Use a ClickHouse binary with FixedArray and tensorGraphEvaluate linked to TE.
Run in this directory after the standalone tests.

```sh
export CLICKHOUSE=/path/to/clickhouse
python clickhouse.py
python clickhouse.py --spinup 1200
```

[The SQL generator](clickhouse.py) writes initial.bin and weather.sql.
ClickHouse local reads the initial state, executes four stages per step on CPU,
and recycles intermediate Memory tables. The first stage keeps the original
fields under separate names for the next two stages. A snapshots table records
each complete step with a sequence number. The script exports ten fields to
snapshots.bin before the temporary database closes. Each invocation replaces
the three generated files. The second command initializes from a raining state
after 600 simulated seconds in standalone TE.

## Checks on black

Linux, RTX 4070 Ti SUPER, TE b0d9cbc. Timings are single runs with initialization
reported separately. Peak bytes are the largest per-call TE working allocation
in each memory space. They exclude caller arrays, cached maps, CUDA context and
database storage. See [the run log](results.txt).

| Domain Z × Y × X | Backend | Steps | Init (s) | Run (s) | Host / device working bytes |
|---|---|---:|---:|---:|---:|
| 16 × 32 × 32 | CPU | 1200 | 0.0036 | 5.8448 | 1703944 / 0 |
| 16 × 32 × 32 | CUDA | 1200 | 0.1609 | 3.9001 | 196608 / 2097152 |
| 16 × 256 × 256 | CUDA | 1200 | 0.1524 | 79.4035 | 12582912 / 134217728 |

The standalone CPU and CUDA calculations on the small domain differ by at
most 0.0052 m/s in vertical velocity and 0.000000096 mm in accumulated rain.
The initial cloud and rain fields are zero. At 200 s the peak cloud water
reaches 0.36 g/kg. At 600 s peak surface accumulation is only 0.00115 mm.

The separate reference check uses 16,384 randomized cells with fixed density
and Exner function, including dry columns. After ten 5 s steps the largest
absolute errors across both backends against Fortran are 0.000062 K in
potential temperature, under 4e-8 kg/kg in all water species and under
1.5e-6 mm in accumulated rain. The dynamics tests check the pressure force
against an analytic perturbation, residual velocity below 0.001 m/s after
50 s at rest, and rain production with relative dry mass and water budget
errors below 1e-4. The two database tests each require exact equality with
standalone CPU for five snapshots of ten fields on 4,096 cells.

## A one-hour Arkansas hindcast

Run this separate historical case in the same Linux environment after building
the bridge. [MRMS acquisition](../mrms/fetch.py) prepares the radar file used by
the earlier [translation experiment](../mrms/README.md). Reuse it if present.

```sh
python -m pip install eccodes scipy pyproj matplotlib
(cd ../mrms && { test -f rain.bin || python fetch.py; })
python hrrr.py
python arkansas.py ../mrms/rain.bin
python verify_arkansas.py ../mrms/rain.bin
python plot_arkansas.py
```

1. [Download](hrrr.py) the 01 UTC analysis on 1 May 2025 from
   [NOAA HRRR](https://registry.opendata.aws/noaa-hrrr-pds/). This is an
   observation-assimilating model analysis. Only zero-lead analysis messages
   are selected, from 1000 through 250 hPa at 50 hPa intervals.
2. [Initialize](arkansas.py) on the native Lambert projection with 144 × 128
   cells at 6 km and ten 1 km layers. Smooth horizontally, interpolate to
   constant heights with log pressure, convert specific humidity to mixing
   ratio and approximate vertical velocity from pressure velocity. Where
   available, the 01 UTC MRMS rate replaces the lowest rain mixing ratio
   through inversion of the Kessler flux law. The rest comes from HRRR.
3. Advance 2,400 steps of 1.5 s with RK3 and warm-rain physics. Wind advection
   uses upstream differences because the centered scheme diverged around
   minute 38. Apply a constant Coriolis parameter for 34°N and relax the
   outer 16 cells toward the initial analysis. This is a flat domain with
   fixed lateral forcing and no ice processes. CUDA on black took 39.48 s
   in the time loop, excluding setup and verification. Use `--cpu` for CPU.
4. Save the final instantaneous surface flux in mm/h to forecast.npy.
   Only [verification](verify_arkansas.py) reads 02 UTC MRMS. It samples
   the forecast bilinearly at the original 143,360 points and separately
   averages radar points by nearest 6 km cell, retaining cells with at
   least 30 points. The motion control uses the saved displacement of
   60 pixels east and 24 north. [Plot](plot_arkansas.py) the resulting
   arkansas.npz with one color scale. The generated arkansas.csv can be
   compared with the [saved scores](arkansas-results.csv). CSI is the
   intersection divided by the union of cells meeting the threshold.

On the radar grid, mean intensity was 1.14 mm/h versus 2.64 observed.
TE had lower RMSE than translation (6.61 vs 7.66 mm/h) but higher MAE
(2.80 vs 2.59 mm/h). At 1 mm/h TE missed 56,372 of 75,356 observed wet
points. The poor coverage persisted at 6 km. This one case does not establish
forecast skill or isolate the contributions of the missing physics.
