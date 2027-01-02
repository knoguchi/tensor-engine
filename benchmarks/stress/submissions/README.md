# Joining consecutive graph submissions

On black (RTX 4070 Ti SUPER, P-core 8), compare the same release executable
with `TE_SUBMISSION_FUSION=0` and `1`. Both use `TE_PTX=0`. This tests
the two execution paths in the current build. It does not compare commits.

| Workload | First baseline → joined, ms | Warm baseline → joined, ms | Warm time change | Warm kernel launches |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 Wide, prefill 128 | 139.583 → 137.852 | 1.9127 → 1.9558 | +2.26% | 278 → 276 |
| Qwen4 Wide, decode 16 | 22.402 → 22.228 | 10.9841 → 11.0117 | +0.25% | 2,540 → 2,508 |
| D2Q9 cylinder, 256 steps | 55.332 → 51.259 | 50.5558 → 45.6905 | −9.62% | 5,888 → 5,760 |

The loop submits 128 pairs instead of 256 individual steps. It keeps all
32 observation points. Every paired round was faster. All nine Float32
populations at every cell of the 256 × 96 grid matched the original
execution exactly in the first and last trial of each process.

Wide links the shared expert's private result to the residual expression.
Routing readbacks and state updates remain boundaries. All 17 predictions
per trial matched over 48 trials with a fixed continuation. This checks
greedy token IDs, not logits. Prefill throughput changed from 66,922 to
65,445 tok/s and decode from 1,457 to 1,453 tok/s. Fewer launches did
not improve end-to-end timing, so the opt-in switch remains off by default.

In the initial joined implementation, the larger gated expression used
the general evaluator. Mean summed prefill time in expression_map increased
from 161.8 to 243.5 µs. Adding a register path for a gated value followed
by scaled additions reduced that cost. In the final trace expression_map
plus expression_register_map took 297.9 → 290.9 µs per warm prefill.
Kernel durations alone do not account for the remaining wall-time change.

## Method

Use four rounds per mode in alternating order, each in a new process.
The first column reports trial zero in round zero. The warm figures are
medians of the remaining five trials per round (20 per mode). Wide uses
a 512 MiB device budget and a 96 MiB BF16 cache. The fixture digest and
token sequence are checked by the runner. Wind collects every eighth step.
Timing excludes model loading and instrumented runs.

Separate Nsight Systems traces use NVTX scopes around the same calls.
Attribute actual GPU kernels by correlation ID and CPU launch time.
The counts in the table are per warm trial and identical across five
warm trials. Decode counts cover the entire 16-token continuation.
The first trial includes extra work such as packing weights. See
[all counts](kernels.csv), [timings and predictions](trials.csv) and
[checkpoint errors and digests](checks.csv).

Run on black from the workspace root with the Wide fixture, Python with
NumPy, CUDA and Nsight Systems. The last command reads the saved data
locally. Use `--profile-only` after the fixture path to repeat the traces
without replacing existing timing data.

```sh
bash benchmarks/stress/submissions/run.sh /path/to/wide
python3 -B benchmarks/stress/submissions/run.py --out benchmarks/stress/submissions
```

The runner saves reports and SQLite exports under
`target/submissions258/{qwen4,wind}-{0,1}.*` on the measuring host.
