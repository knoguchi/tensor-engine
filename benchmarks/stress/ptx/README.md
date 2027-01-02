# CUDA expression specialization on black

RTX 4070 Ti SUPER, P-core 8, release build. Compare the same executable
with `TE_PTX=0` (existing interpreter and hand-written fast paths) and
`TE_PTX=1` (specialize eligible programs via the CUDA driver). Four paired
rounds alternate order. Each process runs six trials. Warm figures are
medians of the 20 timings per mode after excluding each process's first
trial. Cold figures are single observations from round zero. Measurements
exclude process startup and loading the model.

| Workload | First baseline, ms | First PTX, ms | Warm baseline, ms | Warm PTX, ms | Throughput before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wide prefill, 128 tokens | 136.531 | 483.233 | 1.9315 | 1.9382 | 66,271 → 66,041 tok/s |
| Wide decode, 16 tokens | 22.100 | 146.486 | 11.0166 | 10.8638 | 1,452 → 1,473 tok/s |
| Cylinder, 256 steps | 54.669 | 88.849 | 51.8150 | 40.5119 | 4,941 → 6,319 steps/s |

Wind took 21.8% less time. For Wide, pooled throughput changed by
−0.35% and +1.40%. Individual prefill round medians favor PTX by
0.1–4.3% despite the slight reversal when pooled. The difference is
small relative to run variation. The expression share of a GPU trace is
not a prediction of wall time saved. Unsupported expressions, arithmetic,
launches, indexing and data movement remain. Leave specialization opt-in.

## Cost and reuse

| Per six-trial process | Driver cache initially empty, ms | Later processes, median ms | Modules loaded | In-process hits | Failed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Wide | 474.022 | 3.322 | 91 | 4,193 | 0 |
| Wind | 44.959 | 0.353 | 11 | 30,709 | 0 |

Each workload and mode uses its own initially empty CUDA_CACHE_PATH.
Later processes share that directory but create a new device cache.
Timers cover PTX generation, module loading and function lookup on cache
misses. They do not isolate driver compilation from those other costs
or count driver disk hits. These times are **included** in trial timings
where the misses occur. In-process hits reuse a loaded function without
these steps. Counts exclude unsupported instructions and block sums.
The wind workload already reuses functions within its first 256 steps.

## Results and reproduction

- Qwen4 Wide uses a 96 MiB BF16 matrix cache, 512 MiB device budget,
  fixed token IDs and fixed continuation. All 17 greedy predictions per
  trial matched across 48 runs. This checks token IDs, not logits.
- The D2Q9 cylinder has 256 × 96 cells. Every eighth step is saved.
  In each process compare the first and last trial with the first baseline
  at all 32 checkpoints, across nine distributions. The maximum absolute
  error was zero. All final checkpoint files had the same SHA-256.
- The CUDA loader trace for the specialization reuse test on black showed
  libcuda and no libnvrtc. This does not exercise a ClickHouse process.

From the workspace root on black with the Wide fixture and NumPy available,
run the following commands. The script validates the safetensors digest.
The last command only reads the saved [trials](trials.csv) and
[process counters](processes.csv) and works without a GPU.

```sh
bash benchmarks/stress/ptx/run.sh /path/to/wide
python3 -B benchmarks/stress/ptx/run.py --out benchmarks/stress/ptx
```
