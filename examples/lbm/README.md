# Wind tunnel

Watch the flow from left to right. Blue marks clockwise rotation and orange
marks counterclockwise rotation. White streaks follow passive tracers in
the computed velocity field. Both videos show standalone TE running on
an RTX 4070 Ti SUPER. [Run the same graph in SQL](clickhouse.md) to inspect
the nine populations at selected steps.

## Check the cylinder wake

<video controls muted playsinline preload="metadata" width="100%" src="media/wake-small.mp4"></video>

At Reynolds number 100 the wake alternates between positive and negative
transverse velocities. A probe four diameters downstream of the center
samples every 40 steps. After step 10,000, interpolate the upward zero
crossings. Twelve full cycles give a mean period of 1,387.18 steps with
standard deviation 17.57. The Strouhal number D / (U × period) is 0.173,
about 5% above the [published comparison range of 0.164–0.165](https://ucns3d-team.github.io/UCNS3D/Tutorials/T05_laminar_cylinder/).
The finite periodic domain and the stair-step surface limit accuracy.
This checks the shedding frequency only.

## Compare the wing angles

<video controls muted playsinline preload="metadata" width="100%" src="media/airfoil-small.mp4"></video>

The three panels show independent runs at fixed angles of attack. The wake
is nearly straight at 0°, wavy at 10° and rolls into larger vortices close
to the wing at 20°. The color scale is identical across the three panels.
The [B737B midspan coordinates](https://m-selig.ae.illinois.edu/ads/coord/b737b.dat)
come from the University of Illinois [airfoil database](https://m-selig.ae.illinois.edu/ads/coord_database.html).
The driver interpolates each surface and rotates the section around its
quarter chord. These low-speed 2D runs at Re 800 cannot predict the stall
angle, lift or cruise behavior of a full-scale aircraft.

## Check the simulation on macOS

With Rust, a C compiler and NumPy, run from the repository root.
The GPU flag selects the default Metal device in this build.

```sh
cargo build --release --locked -p tensor-engine --features metal
cd examples/lbm
./build.sh
python3 check.py --gpu --steps-only
```

## Reproduce the runs

Use Linux with CUDA, Rust, a C compiler, Python 3.12, FFmpeg with libx264,
and Lato Regular and Bold in /usr/share/fonts/truetype/lato. Allow about
2 GB for the sampled velocities. Run from the repository root.

```sh
cargo build --release --locked -p tensor-engine --features cuda
cd examples/lbm
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy matplotlib opencv-python-headless pillow
./build.sh
python case.py
python check.py --gpu
python render.py cylinder
python wing.py
python render.py wing
```

[The check](check.py) compares 40 complete steps against an independent
Float64 NumPy update with an absolute tolerance of 4e-6 before measuring
the cylinder period. [The renderer](render.py) writes wake.mp4 and
airfoil.mp4 from the final 240 sampled fields at 20 fps. The handbook
embeds half-width copies. The colors show the out-of-plane velocity curl
multiplied by length / speed, clipped at ±2 for the cylinder and ±6 for the
airfoils. Tracers use four substeps per frame with bilinear velocity sampling.

| Case | Grid | Length in cells | Speed | Steps | Sample interval | Elapsed on black |
|---|---|---:|---:|---:|---:|---:|
| Cylinder | 448 × 240 | 18 | 0.075 | 28,000 | 40 | 8.28 s |
| B737B 0° | 768 × 384 | 96 | 0.070 | 32,000 | 50 | 20.55 s |
| B737B 10° | 768 × 384 | 96 | 0.070 | 32,000 | 50 | 20.28 s |
| B737B 20° | 768 × 384 | 96 | 0.070 | 32,000 | 50 | 20.24 s |

Single runs include initialization, sampling and field writes. Rendering is separate.

## How one step works

[The graph](lbm.py) stores nine Float32 populations per cell, flattened
in direction-major order. A single gather streams from upstream neighbors.
Links hitting a solid return the opposite population at the fluid cell
(halfway bounce-back). The transverse boundary is periodic. The left inlet
uses equilibrium populations and the right outlet copies the adjacent
column. A small initial transverse perturbation breaks symmetry.

Sum the populations for density and divide their first moment by density
for velocity. For each direction with dot product d between lattice and
fluid velocities, equilibrium is weight × density × (1 + 3d + 4.5d² − 1.5|u|²).
BGK collision relaxes toward equilibrium at rate 1 / (0.5 + 3UL/Re).
[The C loop](resident.c) keeps the result on the device via te_model_run
and reads it back only for samples. No CFD-specific TE operators are needed.

## Follow one population through the code

With the bridge built, run `python trace_step.py` in examples/lbm. Use
`--gpu` to run the same step on the selected GPU. [The trace](trace_step.py) writes
the actual TE graph to step.te and a self-contained query to step.sql.
The tiny example uses U = 0.05, length = 1 and Re = 0.5 to make the
relaxation rate easy to follow. It tests indexing and arithmetic.

```python
solid = np.zeros((3, 5), dtype=bool)
solid[1, 1] = True
links, inlet, start = setup(solid, 0.05)
```

Each of the 15 sites holds nine numbers. Index the array as
`start[direction, y, x]`. Direction 0 is rest, 1–4 are east, north,
west and south, and 5–8 are northeast, northwest, southwest and southeast.
The flattened index is `direction * 15 + y * 5 + x`.

At (2, 1), site 7, the eastbound population normally comes from site 6
to the west. Site 6 is solid. [setup](lbm.py) instead takes the westbound
population at site 7 itself. That is the bounce-back rule.

```python
assert links[1, 1, 2] == 3 * 15 + 7   # reflected, index 52
assert links[3, 1, 2] == 3 * 15 + 8   # from the east, index 53
```

The first two lines below apply the link map and select the 15 eastbound
values. The last two show how the generated graph computes the eastbound
output after it has calculated density and velocity.

```text
(s (gather (concat f inlet 0) links 0))
(p1 (slice s 0 15 15))
(d1 (add (mul u 1.0) (mul v 0.0)))
(h1 (add (mul p1 -0.25) (mul (mul rho 0.1388888888888889) (add base (mul d1 (add (mul d1 4.5) 3.0))))))
```

Here is the same arithmetic for one cell in [the independent check](trace_step.py).

```python
p = np.concatenate([start.ravel(), inlet])[links[:, 1, 2]].astype(float)
rho = p.sum()
u, v = C.T @ p / rho
d = C @ [u, v]
eq = W * rho * (1 + 3 * d + 4.5 * d**2 - 1.5 * (u*u + v*v))
expected = p + 1.25 * (eq - p)
```

The trace gives density 0.9666667 and velocity (0.0172414, 0).
The incoming 0.0952778 relaxes toward 0.1130587. Since the rate is
1.25, it passes equilibrium and reaches **0.1175040**. The two constants
in h1 are 1 − 1.25 and 1.25 × 1/9. The output joins h0 through h8 in
the original order.

In [resident.c](resident.c), `te_model_load` binds the fixed links and inlet.
Each `te_model_run` consumes the previous tensor and returns a new one.
The caller releases the old handle and assigns `state = next`.
Only sample steps and the final step call `te_tensor_read`. In the
[SQL version](clickhouse.md) the TE loop carries the state and ClickHouse stores selected frames.
