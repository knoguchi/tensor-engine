# Stable bindings on the two CUDA language model workloads

## Results

All 1,548 Granite predictions and 1,020 Qwen4 predictions in the timed
processes, including cold calls, matched the saved TE references.
The checks cover fixed inputs repeated across sequences. Qwen4 changed
in opposite directions at the two lengths. Granite stayed within 0.1%.
The measurements do not show a consistent reduction in elapsed time.

| Model | Prompt | #230 ms | Current ms | Change | Builds / replays / invalidations | TE peak bytes | NVML peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite | 128 | 174.353 | 174.364 | +0.01% | 2 / 770 / 0 | 1,454,564,312 | 1,638 |
| Granite | 4096 | 347.489 | 347.758 | +0.08% | 2 / 770 / 0 | 2,113,204,440 | 2,246 |
| Qwen4 | 32 | 13.541 | 13.315 | −1.67% | 30 / 1120 / 0 | 329,650,616 | 544 |
| Qwen4 | 128 | 14.703 | 14.793 | +0.61% | 30 / 1120 / 0 | 361,666,112 | 576 |

Both sets of counters and peak memory measurements were unchanged
from #230. The new Qwen4 32-token run remains slower than the
[direct control](../../replay/qwen4/README.md) at 13.027 ms. Likewise
the 128-token control took 14.358 ms.

## Protocol

On black (RTX 4070 Ti SUPER, logical P-core 8) we reran only the current
release binaries with replay enabled. The control samples come from
[#230 Granite adaptive](../../replay/granite/trials.csv) and
[#230 Qwen4 replay](../../replay/qwen4/trials.csv). Separate runs can
differ in clock speed and system load. Small timing changes do not by
themselves establish a speedup.

* [Granite](granite.csv) uses Granite 3.1 1B A400M Q8_0 with a 6 GiB
  session and 128 fixed decode inputs. PreparedQ8 already owns persistent
  bindings. It serves as a control for the general runtime changes.
  Each length uses five warm sequences after one cold run. The CSV
  records cumulative counters and the maximum TE allocations for
  weights, KV, inputs, outputs and scratch.
* [Qwen4](qwen4.csv) uses the two-layer synthetic Wide fixture with
  Float32 products, a 512 MiB resident budget and 16 fixed decode inputs.
  Each timing process runs one cold and five warm sequences. We use
  two processes at 32 tokens and eight at 128 tokens. The CSV records
  counter increments per sequence and the resident buffer pool high-water
  mark. It omits other allocations from that pool metric.

Times are medians of prefill plus decode per warm sequence, excluding
setup and sequence resets. Counters include the cold run and cover one
six-sequence process. Each build includes the first launch. Device
process memory uses separate [NVML sampling](../../replay/monitor.py)
at roughly 1 ms intervals, including the CUDA context and driver.
Sampling can miss brief peaks. Qwen4 round 0 contains only the memory
trial. Granite repeats the process peak across the six rows and stores
the memory trial sample count.

## Reproduce

Run at the repository root with Python 3.11 or later, the same
[Granite fixture](../../replay/granite/README.md) under `model/` and
[Wide fixture](../../replay/qwen4/README.md) under `wide/`. The harness
checks both weight digests before running their respective models.

```sh
cargo build --locked --release -p tensor-engine-llm --features cuda,qwen4 \
    --example stress_granite --example qwen4
python3 benchmarks/stress/bindings/models/run.py target/models231
```

To inspect saved trials without running inference, use

```sh
python3 benchmarks/stress/bindings/models/run.py benchmarks/stress/bindings/models --report-only
```
