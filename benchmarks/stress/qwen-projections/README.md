# Qwen4 Wide shared projections

[Session trials](trials.csv) and [throughput](summary.csv) use the Wide
fixture, Float32 resident execution, 512 MiB device budget, default
backend settings and the fixed token streams from the stress runner.
No optional BF16 cache or CUDA region replay was enabled. The CUDA
processes used P-core 8 on black. Each fresh process ran six times.
For each phase take the median duration of runs 1–5, then the median
across five processes. Decode measures 16 fixed continuation steps.

| Device | Prompt | Prefill #263 → current (tokens/s) | Decode #263 → current (tokens/s) |
| --- | ---: | ---: | ---: |
| M4 Pro Metal | 32 | 8,663 → 9,970 (+15.09%) | 760 → 865 (+13.73%) |
| M4 Pro Metal | 128 | 25,270 → 30,169 (+19.39%) | 717 → 847 (+18.22%) |
| RTX 4070 Ti SUPER CUDA | 32 | 17,961 → 20,080 (+11.79%) | 1,361 → 1,586 (+16.55%) |
| RTX 4070 Ti SUPER CUDA | 128 | 56,308 → 62,068 (+10.23%) | 1,304 → 1,504 (+15.34%) |

Use the archived candidate process medians from #263 for the comparison
above. Metal uses [controls](../v0.7.0/controls.csv), CUDA 32 uses
[round one](../v0.7.0/idle/llms1.csv) and [round two](../v0.7.0/idle/llms2.csv),
and CUDA 128 uses [idle pairs](../v0.7.0/idle/idle-pairs.csv).
The summary also includes the [single process](../v0.7.0/idle/short/timings.csv)
results. Its Metal 128 prefill ranged from 5.02 to 8.67 ms, so using only
that session would overstate the gain. Historical comparisons include
machine variation and all changes since #263.

All 120 runs matched all 17 [archived predictions](../v0.7.0/idle/short/predictions.csv)
including the cold run in each process. Each process reported 618 fewer
matrix products across its six runs. This counter measures graph rewrites.
It does not measure GPU kernel launches.

## Reproduce

Build the example with the corresponding backend. Set `WIDE` to the same
checkpoint and `gpu` to `metal` or `cuda`. Run from the repository root.

```sh
cargo build --locked --release -p tensor-engine-llm --features "$gpu,qwen4" --example qwen4
for i in 1 2 3 4 5; do
    python3 benchmarks/stress/run.py qwen "$gpu" --wide "$WIDE" || exit 1
    mkdir -p "target/stress/r$i"
    cp target/stress/*-"$gpu"-qwen-* "target/stress/r$i/"
done
```

Collect both hosts' files under the same five directories, then run
`python3 -B benchmarks/stress/qwen-projections/compare.py`. A prediction
mismatch, missing session or inactive planner fails the comparison.
