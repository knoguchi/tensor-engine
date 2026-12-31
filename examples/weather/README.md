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
The standalone runner binds maps as shared tensors. State passes through host
memory between calls, including on CUDA. Device runs require nonzero device
working memory.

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
