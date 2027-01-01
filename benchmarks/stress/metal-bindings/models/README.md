# Metal bindings in the language model fixtures

All 3,096 Granite and 1,632 Qwen4 prediction IDs matched the saved
Metal reference, including the cold sequences. Physical allocation
counts and peak buffer sizes were identical with bindings off and on.

| Model | Prompt | Off ms | On ms | Change | Allocations | Metal peak bytes | Process peak bytes off → on |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite | 128 | 803.7536 | 705.4523 | −12.23% | 260 | 1,457,304,240 | 1,562,429,144 → 1,562,412,712 |
| Granite | 4096 | 2606.1544 | 2532.7322 | −2.82% | 260 | 2,156,855,088 | 2,269,103,832 → 2,265,777,880 |
| Qwen4 | 32 | 26.7748 | 28.0993 | +4.95% | 314 | 327,937,324 | 659,801,456 → 661,718,408 |
| Qwen4 | 128 | 30.2753 | 30.8005 | +1.73% | 244 | 350,188,208 | 685,360,520 → 686,147,024 |

Granite ran the same code in both modes. Its timing differences illustrate
run-to-run variation. Qwen4 ran slower in the pooled medians, but at
each length two pairs were faster and two slower. There is no consistent
speedup. Each Qwen4 process reused 6,120 prepared dispatches when enabled.
The 32-token case built 1,014 plans and hit 468 preferred slots. The
128-token case built 1,320 plans and hit 569 preferred slots. All three
counters were zero with the switch off.

## Method

Run both modes from the same release binary on Apple M4 Pro. A process
uses six sequences with a fixed continuation, counting the first for
correctness and memory and excluding it from the timing median. Sequence
times sum prefill and decode within each trial. Model loading and
between-sequence resets are outside the timer. Every prediction must
match the [saved Metal IDs](../../baseline/predictions.csv).

* [Granite Q8_0](granite.csv) uses 128 decode steps. Its dedicated Metal
  path allocates all 242 weights and 18 other buffers before the first
  sequence and keeps them alive. This is a control. The switch has no
  effect on its execution. One process per mode and length runs with
  the mode order reversed for 4096.
* [Qwen4 Wide](qwen.csv) uses the synthetic two-layer Float32 fixture,
  a 512 MiB budget and 16 decode steps. Four pairs of processes run per
  length with alternating order. The counters cover the physical Metal
  graph buffer pool. Dispatch plan hits count cached launches, while
  slot hits count successful reuse of the preferred idle buffer.

The CSV repeats process totals on each row. Use the maximum per mode
across processes for physical allocation counts and peak bytes. The
Metal totals exclude driver resources. The separate macOS peak memory
footprint comes from `/usr/bin/time -l` and includes initialization.
Apple unified memory means these metrics overlap.

## Reproduce

Use the [standard fixtures](../../README.md), Python 3.11 or later and
gguf. The script checks both input hashes and streams the packed Granite
weights before inference. Run from the repository root with a new output
directory.

```sh
cargo build --locked --release -p tensor-engine-llm --features metal,qwen4 --example stress_granite --example qwen4
dir=benchmarks/stress/metal-bindings/models
python3 "$dir/run.py" target/metal-models --gguf "$GRANITE_GGUF" --wide "$WIDE"
python3 "$dir/run.py" "$dir" --report-only
```
