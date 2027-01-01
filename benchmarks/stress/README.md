# Shared runtime benchmarks

See the [v0.7.0 release review](v0.7.0/README.md) for timings, known numerical errors and same-host controls against the [v0.6.0 archive](v0.6.0/README.md).

See [automatic CUDA region replay](replay/README.md) for a direct comparison on all four workloads.

Start with the [Metal component probes](metal/README.md) or the short stage
runner below. The [baseline](baseline/timings.csv) covers the four application
paths before the Metal component changes. It uses develop a2dbb0b
(runtime identical to c423e98), Apple M4 Pro and black's RTX 4070 Ti SUPER.
Black uses logical P-core 8 for fresh runs. #218 is excluded.

The [Qwen4 CUDA comparison](qwen-cuda/README.md) breaks down prefill and decode
by operation and measures prefix batching and CUDA graph replay.

## Fixed inputs and results

Medians in tokens/s for prefill and decode, then wall time for each trajectory.
The CPU tests use two timed trials after one cold run. GPU LLM tests use five
after one cold run except the [saved Qwen4 CUDA trials](baseline/qwen-cuda.csv)
at c423e98, with 10 and 40 warm samples across rounds. Balanced fixed inputs
keep a prediction difference from changing the next token.

| Case | Mac CPU | Metal | Linux CPU | CUDA |
| --- | ---: | ---: | ---: | ---: |
| Granite 128 + 128 | 32 / 16 | 4,260 / 196 | 37 / 18 | 28,270 / 753 |
| Granite 4096 + 128 | — | 5,541 / 144 | — | 70,656 / 441 |
| Qwen4 Wide 32 + 16 | 160 / 121 | 4,092 / 401 | 150 / 118 | 5,856 / 512 |
| Qwen4 Wide 128 + 16 | 161 / 120 | 5,322 / 390 | 148 / 114 | 8,033 / 489 |
| D2Q9 256 steps | 137 ms | 52 ms | 155 ms | 52 ms |
| Weather 1200 steps | 1,712 ms | 2,274 ms | 2,264 ms | 3,169 ms |

* Granite 3.1 1B A400M Instruct uses [fixed tokens](../granite/tokens.txt)
  and Q8_0 weights. The CPU reader uses F32 expansion. CUDA uses Q8_1
  activations and prepared replay. The prepared direct control is
  `black-direct`. The previous Metal benchmark used a different continuation.
  For 128 tokens, CUDA direct and replay agree with one another and differ
  from both CPUs and Metal at decode steps 11 and 110 (326 vs 544 and
  4253 vs 31). The cause is unconfirmed. At 4096 tokens all three GPU
  paths agree. CPU coverage is limited to the short case.
* The two-layer Qwen4 Wide fixture uses 512 MiB on GPU and token
  `(4 + 17*i) % 8191`. All four TE paths agree at all 34 prediction
  positions. [Predictions](baseline/predictions.csv) use position 0 for
  the last prompt logit. [CUDA profiles](baseline/qwen-cuda-profile.csv)
  reuse the earlier Nsight capture, with one prefill and 16 decode steps
  per warm run. The `llama` comparison is outside this baseline.
* Wind uses a 256 × 96 cylinder, Re 100, ten trials and sampling every
  eight steps. Weather uses three trials on a 16³ bubble at dt 0.5 s.
  All [312 checkpoint comparisons](baseline/errors.csv) passed, including
  192 bit-identical wind comparisons. Field tolerances are defined in
  [compare.py](../../examples/weather/compare.py). These short cases
  supplement the [long validation runs](../performance/cross-platform/v0.5.0/times.csv).

## Reproduce

Run from the repository root with NumPy and gguf installed. Set
`GRANITE_GGUF` to the local GGUF file and `WIDE` to the directory containing
the Qwen4 Wide fixture. The packed weights SHA-256 is
`647eb0fb183483e336d008983916dbc9723555e80009fcac8a43731157802670`.
Wide test.safetensors has SHA-256
`9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f`.
Use an empty model directory and separate output directories per revision.

```sh
gpu=metal  # cuda on black with the CUDA toolkit on PATH
cargo build --release --locked -p tensor-engine --features "$gpu"
(cd examples/weather && ./build.sh)
(cd examples/lbm && ./build.sh)
python3 benchmarks/stress/run.py stages "$gpu"
python3 benchmarks/stress/run.py stages "$gpu" --trace
python3 benchmarks/stress/report.py --stages-only --out target/stage-report
```

The stage probe samples a single wind step with readback and replays
RK1, RK2, RK3 and Kessler physics separately against frozen inputs.
All stages include host I/O, including on Metal. Each has eight samples
after the initial observation. Their sum cannot predict a resident
trajectory. Inspect [profile.csv](baseline/profile.csv) separately from
elapsed time. Metal reports command buffers, waits and explicit copies.
Nsight Systems reports CUDA kernel, API and memcpy totals across the probe.
Memcpy kinds 1 and 2 are upload and download. GPU and host times overlap.

For a new baseline, select individual workloads as needed. Use a separate
trace invocation for Qwen4. Granite reports native counters directly.

```sh
cargo build --release --locked -p tensor-engine-llm --features "$gpu,qwen4" --example stress_granite --example qwen4
python3 tensor-engine-llm/examples/granite/export.py "$GRANITE_GGUF" model --q8
sim=benchmarks/performance/cross-platform/simulations.py
python3 "$sim" fixtures
for device in cpu "$gpu"; do
    python3 benchmarks/stress/run.py granite "$device"
    python3 benchmarks/stress/run.py qwen "$device" --wide "$WIDE"
    python3 benchmarks/stress/run.py sim "$device"
done
```

Combine both hosts' target/stress and target/simulations files by their
host-prefixed names. Keep the simulation fixtures on the reporting host.
Use `python3 "$sim" compare` before `python3 benchmarks/stress/report.py`.
For this baseline only, omit fresh CUDA Qwen4 timings and pass
`--saved-qwen benchmarks/stress/baseline/qwen-cuda.csv` to the report.
The report rejects mixed sources. Raw examples and profiler exports stay
under target. [Trials](baseline/trials.csv) include run 0 when available.
[Counters](baseline/counters.csv) are the last process totals for model
runs. Simulation peaks are per TE call. Device cache size, Metal buffer
footprint and live allocation peaks have different scopes. Missing counters
are unavailable. Keep these distinctions when comparing revisions.

## Release validation

Use a clean workspace on each host at the same revision. Run the build and
model commands above once. The same fresh model trials serve both schedules.
For short trajectories, keep the defaults and run the report with
`--release`. For long trajectories, run these commands on each host.

```sh
sim=benchmarks/performance/cross-platform/simulations.py
TE_LONG=1 python3 "$sim" fixtures
for device in cpu "$gpu"; do
    python3 benchmarks/stress/run.py sim "$device" --long
done
```

The runner also accepts `TE_LONG=1` for simulations. On black it verifies
the requested P-core before starting each benchmark. Long trajectories
write to `target/long` with separate `*-sim-long` logs under `target/stress`.
Merge the host-prefixed files in both directories on the reporting host.
Keep its matching fixtures. Run both checks even if comparisons fail.

```sh
status=0
TE_LONG=1 python3 "$sim" compare || status=1
python3 benchmarks/stress/report.py --long --release || status=1
test "$status" -eq 0
```

| Schedule | Wind steps / interval / trials | Weather steps / interval / trials | Comparisons | Report under target/stress |
| --- | --- | --- | ---: | --- |
| Short | 256 / 8 / 10 | 1200 / 600 / 3 | 312 | report |
| Long | 4096 / 64 / 3 | 2400 / 600 / 3 | 624 | report-long |

Each timing row in `times.csv` carries its step count and sampling interval.
The report uses the former as trajectory size and records the latter in
`counters.csv` as `sample_interval`. Release mode requires fresh model runs
including the CUDA direct control, all simulation trials, each pairwise
checkpoint at the original tolerance and long-run conservation records.
It rejects missing, duplicate and mixed schedules. Check
`predictions.csv` against the reference revision separately. A mismatch
across devices can predate this run. Numerical failures return a nonzero
status after writing the metrics and `failed-checkpoints.csv`. Archive
`times.csv`, `errors.csv` and the long run's `drift.csv` with the report.
