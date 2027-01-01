# Four Metal workloads on M4 Pro

Release build a8c4b42 versus the [saved pre-optimization baseline](../../baseline/timings.csv).
The comparison covers both rounds of Metal changes together. It uses the
[shared fixtures and timing protocol](../../README.md). CPU and CUDA
controls were reused. Each rate uses five warm samples after one cold run.
Wind uses ten trials and weather uses three. See [individual trials](trials.csv)
and [minima, medians and maxima](timings.csv).

| Workload | Before | After | Change |
| --- | ---: | ---: | ---: |
| Granite prefill 128 | 4,260 tok/s | 4,311 tok/s | +1.19% |
| Granite decode after 128 | 195.7 tok/s | 200.5 tok/s | +2.47% |
| Granite prefill 4096 | 5,541 tok/s | 5,559 tok/s | +0.33% |
| Granite decode after 4096 | 144.2 tok/s | 146.5 tok/s | +1.60% |
| Qwen4 prefill 32 | 4,092 tok/s | 4,317 tok/s | +5.50% |
| Qwen4 decode after 32 | 400.8 tok/s | 450.8 tok/s | +12.48% |
| Qwen4 prefill 128 | 5,322 tok/s | 5,568 tok/s | +4.63% |
| Qwen4 decode after 128 | 389.5 tok/s | 439.1 tok/s | +12.73% |
| Wind, 256 steps | 52.48 ms | 49.26 ms | −6.14% |
| Weather, 1200 steps | 2274.05 ms | 1612.91 ms | −29.07% |

Granite uses its own Metal path. Its small changes may reflect run-to-run
variation. The weather trials ranged from 1480 to 1836 ms, spanning the
saved Mac CPU median of 1712 ms. The reported peak device bytes per weather
call fell from 524288 to 491520. Other [recorded counters](counters.csv)
were unchanged. These counters exclude process and driver memory.

For the 128-token Qwen4 case, a [separate trace](profile.csv) of three
repetitions showed 4314 GPU command buffers and 75 completion waits, versus
4314 command buffers and 4314 waits [before](../../baseline/profile.csv).
Total wait time fell from 62.64 to 50.92 ms. Upload and download bytes
matched. The trace includes the cold run. Qwen4 does not invoke the new
explicit rank-one scan. These measurements cannot isolate individual
changes or establish how much of the speedup came from any one kernel.

All [292 Metal predictions](predictions.csv) matched the previous Metal
results. The reference column compares against CPU or direct CUDA as in
the baseline. All 32 wind snapshots matched byte for byte (SHA-256
11d302f70b55a5a14987655245fd5f6bfb5851e2b31b221a60f800114b3a2ee7).
The [ten weather fields](weather.csv) matched at steps 600 and 1200.
All 312 simulation comparisons including the saved controls passed.
