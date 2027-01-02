# Continuous batching through C on black

The C program links the LLM static library and drives the existing Granite
Q8_0 continuous batch. It runs a local Granite 3.1 1B MoE export on the
RTX 4070 Ti SUPER. The process is pinned to P-cores 0–15. Each batch has
a 3 GiB device budget, a 64-token prompt chunk and 12 KV pages per slot.
The workload mixes 16 prompts of 17, 31, 65 and 128 tokens and generates
320 tokens per trial. Five measured trials follow a warm-up. Model load
and weight upload are outside the timed interval.

The previous path runs one independent sequence at a time with the
existing Rust Q8_1 ordered-Down session and processes each prompt in one
call. The C client keeps as many slots occupied as possible, admitting
new requests when earlier requests finish. A request's latency runs from
admission to its last event, excluding time before admission. The p95
uses the nearest rank across 80 requests per configuration. Throughput
uses the median elapsed time for the entire 16-request trial.

| Execution | Median total ms | Tokens/s | Request p95 ms | Peak active KV pages |
| --- | ---: | ---: | ---: | ---: |
| Independent Rust | 475.921 | 672.381 | 45.345 | contiguous KV |
| C batch, 1 slot | 557.791 | 573.692 | 54.010 | 9 |
| C batch, 2 slots | 501.089 | 638.609 | 103.540 | 15 |
| C batch, 4 slots | 359.253 | 890.738 | 139.678 | 23 |
| C batch, 8 slots | 248.891 | 1,285.705 | 178.842 | 40 |

Eight slots deliver 1.91× the aggregate throughput of independent
generation. Request p95 rises 3.94×. With one active request, the
C batch is 14.7% slower in tokens per second. This comparison includes
the different paged and contiguous execution paths.

Every C prediction matched the direct Rust continuous batch at the same
slot count, admission order and prompt chunk. That is 1,600 out of 1,600
tokens at each setting. Independent generation uses different kernel
shapes and prompt chunking. It matched 1,575 tokens at one slot and 1,465
at two, four and eight slots. The measurement compares complete greedy
sequences, so a different early choice can affect later tokens.

The C client also checked emission in ascending submission order,
empty iterations, invalid prompts, insufficient GPU budget and event
buffer capacity, retry after an admission failure, and stopping on EOS.
Cancelling a partially prefetched request returned its live page to the
idle pool. A replacement request reused it and only the replacement
produced events. After each measured trial the active page count was
zero. Idle pages remained reusable by the batch until its release.
A batch remained valid after the caller released the model handle.
A separate Linux link check called both version functions from one
binary linked with the LLM archive and the existing Tensor Engine
archive. The core reported ABI 3 and the LLM archive reported ABI 1.

## Reproduce

From the repository root on black, link `model/` to the local export
containing `model.txt` and `weights.bin`. The Rust control reads that
directory. The script builds the Linux CUDA C ABI and runs both clients.

```sh
d=benchmarks/performance/c-continuous-batch
out=$(mktemp -d)
bash "$d/run.sh" "$out"
python3 -B "$d/summarize.py" "$out"
```

See the [C measurements](c.csv), [Rust measurements and parity control](rust.csv)
and [summary](summary.csv).
