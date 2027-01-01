# Granite on Apple M4 Pro

At 4,096 tokens llama.cpp with Flash Attention processed the prompt 8.19
times as fast as Tensor Engine Metal. The fastest decode at this length was
llama.cpp with Flash Attention disabled, 3.65 times as fast as TE Metal.
TE Metal used the smallest set of Metal buffers at every length.

## Speed

Each cell gives prefill / decode tokens per second. FA means Flash Attention.

| Prompt | TE CPU | TE Metal | llama.cpp Metal FA off | llama.cpp Metal FA on |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 21.9 / 13.8 | 361.7 / 77.4 | 238.0 / 126.6 | 205.2 / 121.9 |
| 128 | 28.2 / 12.9 | 587.8 / 67.9 | 2792.8 / 208.7 | 2407.6 / 176.6 |
| 512 | 29.2 / 12.8 | 478.4 / 51.3 | 4909.0 / 109.1 | 5004.2 / 112.4 |
| 1024 | 28.6 / 11.8 | 334.0 / 36.3 | 4813.0 / 146.5 | 4615.6 / 63.7 |
| 2048 | 20.6 / 10.0 | 455.0 / 28.3 | 3089.6 / 83.2 | 4568.3 / 33.2 |
| 4096 | 22.3 / 6.8 | 399.6 / 17.9 | 2055.3 / 65.5 | 3274.0 / 26.3 |

To match [#188](../../docs/internal/validation.md#resident-granite-on-metal), each
measurement uses a single process and a single prompt without a warm-up.
Timing excludes loading and context construction and includes greedy
selection. llama.cpp returns logits to the CPU for argmax. TE Metal returns
the selected ID. First-use costs can dominate short runs. At 4,096 the
first llama.cpp decode took 114.05 ms with FA and 20.85 ms without it.
The remaining 15 calls also took longer with FA. These observations do
not establish the cause or steady-state performance.

## Memory

Each cell gives peak process footprint / allocated Metal buffers in MiB.
The CPU column has only the process footprint.

| Prompt | TE CPU | TE Metal | llama.cpp Metal FA off | llama.cpp Metal FA on |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 5111 | 1453 / 1362 | 203 / 1385 | 189 / 1385 |
| 128 | 5144 | 1471 / 1380 | 191 / 1405 | 190 / 1405 |
| 512 | 5272 | 1543 / 1452 | 248 / 1534 | 242 / 1531 |
| 1024 | 5550 | 1654 / 1548 | 307 / 1692 | 296 / 1685 |
| 2048 | 6316 | 1846 / 1741 | 446 / 2013 | 414 / 1996 |
| 4096 | 8772 | 2249 / 2125 | 771 / 2999 | 671 / 2629 |

macOS `/usr/bin/time -l` reports peak memory footprint over the process
lifetime. The external exporter runs separately. llama.cpp maps a 1,354.69
MiB model buffer from the GGUF. File-backed memory can be absent from
the footprint, so ranking total model memory by footprint alone is misleading.
The second value counts TE's fixed Metal allocations or the sum of
llama.cpp's logged MTL0 mapped model, KV and reserved compute buffers.
These are logical capacities. Do not add the columns on unified memory.

## Predictions

The [24 rows](metal-189.csv) include all greedy IDs and the source of each
measurement. Input token i is `100 + (17 * i) % 4000`, starting at zero.
Each run predicts once after prefill and after each of 16 fixed continuation
tokens. This isolates individual disagreements. The input repeats after
4,000 tokens and does not measure natural-language quality.

TE Metal matched TE CPU 102/102 times. Both llama.cpp modes predicted
98 instead of 368 after the 512-token prompt. At 1,024 only FA off differed,
predicting 1474 instead of 975 after prefill and 299 and 2238 instead of 202
at decode steps 13 and 15. Agreement was 98/102 with FA off and 101/102
with FA on. No logit or intermediate activation comparison was performed.

## Reproduce

Used develop `861e51b` with the benchmark changes in #189, macOS 27.0.1,
Homebrew llama.cpp 1.2.0 and ggml 1.3.0. The runner checks the SHA-256
of Granite 3.1 1B A400M Instruct Q8_0 and reuses the eight
[saved TE rows](../performance/cross-platform/metal-granite.csv) through
1,024 tokens. CPU expands the same weights to Float32. Both GPU engines
use Q8_0 weights and Float32 KV. The reference uses one host thread,
a single prefill batch and 25/25 layers offloaded to MTL0. The script
checks the FA setting and presence of FLASH_ATTN_EXT in the graph log.

From the repository root, set MODEL to the GGUF path and use a fresh
directory. Keep it to inspect per-step llama.cpp timings and device logs.

```sh
python3 benchmarks/granite/metal_sweep.py "$MODEL" target/metal-run > results.csv
python3 benchmarks/granite/metal_sweep.py --report target/metal-run > replay.csv
```
