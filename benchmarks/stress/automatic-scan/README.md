# Resident rank-one scans on CUDA and ROCm

The [shared matcher](../../../tensor-engine-runtime/src/device/scan.rs)
recognizes one ordered sequence in ordinary Float32 graph operations.
The CUDA and HIP kernel assigns a 32-lane subgroup to each state column.
Each lane keeps up to four state elements across all steps. Every step
projects the decayed state onto the key, applies the correction, then
projects the updated state onto the query. HIP shuffles stay within each
32-lane subgroup, including on wave64. The kernel writes each projection
and the final state. It requires no device workspace beyond those outputs.

## Qwen4 Wide on black

RTX 4070 Ti SUPER, driver 595.112.13, release build, P-core logical CPU 8,
512 MiB device budget. Use the [standard synthetic fixture](../README.md).
The [saved CUDA trials](../baseline/qwen-cuda.csv) predate the Metal scan.
Only the [new trials](cuda.csv) ran here. This is a historical comparison,
so small decode differences may reflect run-to-run variation.

| Prompt | Phase | Warm trials | Saved tok/s | Fused tok/s | Change |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Prefill | 10 | 5856.29 | 7368.37 | +25.82% |
| 32 | Decode | 10 | 512.43 | 524.02 | +2.26% |
| 128 | Prefill | 40 | 8033.20 | 10977.35 | +36.65% |
| 128 | Decode | 40 | 489.14 | 492.54 | +0.69% |

Rates divide token count by median elapsed time. Each round starts a new
process and excludes its first run from timing. The 16 decode inputs are
fixed. All 17 greedy predictions per run matched the corresponding saved
row in all 60 runs including cold runs. This checks 34 distinct positions,
not bitwise equality of logits. Each six-run process reported the expected
total dispatch count. The per-run average was 18 for 32 tokens and 21 for
128 tokens, including 16 single-step decode calls and one final prompt step.

```sh
cargo build --locked --release -p tensor-engine-llm --features cuda,qwen4 --example qwen4
python3 -B benchmarks/stress/automatic-scan/compare.py "$WIDE" target/scan-results
```

## Correctness

The [same graph tests](../../../tensor-engine/tests/automatic_scan.rs)
passed on M4 Pro, RTX 4070 Ti SUPER, and PantheonSim 0.2.3 with MI300X
(gfx942), RX 6900 XT (gfx1030), T4, A100 and H100 profiles. They check
actual scan counts, offset views, replay with changed inputs, full states
and projections against CPU (absolute error below 2e-6), exact memory
boundaries and rejection of unsafe matches. State row counts include 128
and the unfused 129 case.

The Qwen4 Tiny budget and replay test passed on Metal, physical CUDA
and both simulated AMD profiles with rocBLAS disabled. It checks scan
dispatch, sequential and batched continuation logits, reference logits
(absolute error below 1e-3), transfer counts, reset and recovery. No Wide
throughput or physical AMD results are inferred from simulation.

```sh
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test automatic_scan -- --ignored --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine-llm --features cuda,qwen4 --lib cuda_budget_and_replay -- --ignored
# With the HIP compiler and PantheonSim installed as in GPU correctness CI
for gpu in mi300x rx6900xt; do
  benchmarks/performance/on-black bash ci/pantheonsim.sh "$RUNNER_TEMP/sim" "$gpu"
done
```
