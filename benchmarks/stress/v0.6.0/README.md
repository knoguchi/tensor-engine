# v0.6.0 release review

Tested the Rust workspace at `4d00e49` (#243) with the #244 measurement
scripts. The package version is still 0.5.0. The short release check passes.
**The long check fails 48 comparisons.** Every maximum error, conservation
record and prediction matches its archived value. Keep the failures visible
when deciding whether to accept this known limitation.

## Accuracy and placement

- [Short](short/errors.csv) matches the [shared baseline](../baseline/errors.csv)
  in all 312 comparisons. [Long](long/errors.csv) matches all 624 comparisons
  in the [v0.5.0 archive](../../performance/cross-platform/v0.5.0/errors.csv).
  All 384 long wind comparisons have zero maximum error.
- [Weather failures](long/failed-checkpoints.csv) first appear at the
  1,800-step checkpoint (17), followed by 31 at 2,400. The first recorded
  breach is Mac CPU vs Metal potential temperature, 0.0119934 K against
  0.01 K. Sampling every 600 steps cannot locate the exact onset.
  Maximum absolute relative [mass and water drift](long/drift.csv) is
  6.07e-8 and 4.21e-7 or less respectively, below 1e-4. The archived
  [independent Float64 integration](../../performance/cross-platform/weather-instability/mac-numpy64-events.csv)
  also becomes unstable at step 3,217 with the original scheme. This
  supports a model stability concern beyond the test horizon. It does
  not establish that every earlier rounding difference is harmless.
- All 16 [prediction sequences](long/predictions.csv) match the
  [per-backend reference](../baseline/predictions.csv) including order.
  For Granite 128, direct and replay CUDA still differ from the CPU at
  zero-based positions 11 and 110. Both CPUs and Metal agree. For Granite
  4096 the reference is direct CUDA, with no CPU control. Qwen4 agrees
  throughout TE. The separate llama.cpp discrepancy was not retested.
- [Instrumented replay](long/placement.csv) reproduced each device's
  uninstrumented snapshots exactly. GPU graphs executed zero host
  operations in the measured stages. Per GPU call the wind graph used
  14 operations, each Runge–Kutta stage 72 and physics 35, versus
  [14, 129 and 37](../../performance/cross-platform/v0.5.0/placement.csv).
  Host orchestration remains. Counts are scheduled operations, not
  hardware kernel launch counts.

## Measurements

Medians in prefill / decode tokens per second or milliseconds per
trajectory. The short and long reports reuse one set of model trials.

| Case | M4 Pro CPU | Metal | black CPU | CUDA |
| --- | ---: | ---: | ---: | ---: |
| Granite 128 | 25 / 13 | 3,747 / 174 | 37 / 18 | 28,255 / 752 |
| Granite 4096 | — | 3,013 / 116 | — | 71,301 / 441 |
| Qwen4 Wide 32 | 106 / 80 | 8,878 / 768 | 136 / 113 | 18,704 / 1,402 |
| Qwen4 Wide 128 | 110 / 84 | 24,285 / 662 | 137 / 114 | 55,266 / 1,296 |
| Wind 256 | 200 | 55 | 157 | 51 |
| Wind 4096 | 3,141 | 875 | 4,172 | 547 |
| Weather 1200 | 2,471 | 2,049 | 2,191 | 2,670 |
| Weather 2400 | 4,996 | 4,220 | 4,523 | 5,362 |

[Short samples](short/trials.csv) · [Long samples](long/trials.csv) ·
[Short ranges](short/timings.csv) · [Long ranges](long/timings.csv) ·
[Counters](long/counters.csv)

Long wind and weather peak device allocations were 4,521,984 and 491,520
bytes on each GPU. Weather previously used 524,288 device bytes. Qwen4
Wide 128 peaked at 350,180,016 Metal and 361,651,712 CUDA pool bytes
under a 512 MiB budget. Granite 4096 reported 2,156,855,088 Metal buffer
bytes and 2,113,204,440 CUDA peak bytes. These counters have different
scopes and exclude whole-process memory. Transfer counters are cumulative
over the model process. Weather on CUDA remained slower than black CPU
despite lower latency than the v0.5.0 CUDA run (6,276 ms).

## Mac control

Two cases looked much slower than the original saved measurements. To
check whether the current code accounts for that gap, rebuild the initial
benchmark commit d4ce7ce and 4d00e49 with the same compiler. The
[paired control](mac-control.csv) ran old, new, new, old on the same Mac.
All predicted IDs agreed. Times are warm medians in milliseconds.

| Case | Old prefill / decode | Current prefill / decode | Warm samples per version |
| --- | ---: | ---: | ---: |
| Metal Granite 4096 | 1434.8 / 1073.3 | 1457.0 / 1073.3 | 10 |
| CPU Qwen4 128 | 1154.4 / 191.7 | 1174.1 / 194.2 | 4 |

Prefill took 1.5% and 1.7% longer respectively. Even the old code was far
slower than the [original saved rates](../baseline/timings.csv) on this
run. These small samples cannot explain the historical gap or establish
a persistent slowdown. Other historical comparisons are unpaired.

## Qwen4 CUDA regression check

One process per revision and mode per round, one cold and five warm
trials each. Eight rounds permute the order, then eight reverse it.
The first reverse attempt overlapped placement instrumentation and
was discarded. The [forward](interleave.csv) and [reverse](reverse.csv)
runs below were isolated from other validation jobs. The comparison
uses #240 as a known pre-#241 control. The earlier user report did not
identify its exact previous binary.

| Mode | #240 | #241 | #243 | Paired prefill change vs #240 | Paired decode change vs #240 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 56,327 / 1,311 | 56,083 / 1,304 | 56,050 / 1,300 | −0.18% | −0.73% |
| BF16 cache | 67,752 / 1,467 | 67,600 / 1,461 | 67,162 / 1,454 | −0.33% | −0.74% |
| FP32 replay | 56,310 / 1,279 | 56,447 / 1,273 | 56,172 / 1,270 | +0.15% | −0.96% |

Rates use median durations across 80 warm samples. Percentages use
median within-round throughput changes. #241 vs #240 prefill changed
−0.35%, −0.37% and +0.02% respectively. The reported sustained 3–4%
loss did not reproduce. Decode was slower than #240 in 14, 15 and 14
of 16 rounds at #243. Track this small regression separately. The data
do not isolate a single cause or establish equivalence to llama.cpp.
All 864 sequences, including cold trials, matched the fixed TE reference.

## Reproduction

Follow the [shared runner](../README.md) with empty run directories and
the same release builds on macOS 27.0.1 (M4 Pro) and Linux (RTX 4070 Ti
SUPER, driver 595.112.13, P-core 8). CPU Granite expands Q8_0 weights
to F32. On Mac the Metal loader consumed the Q8_0 stream through a FIFO
per prompt to avoid staging a second model file. CUDA used the 6 GiB
prepared session, both direct and replay. Qwen4 uses fixed IDs, 16 decode
steps and direct FP32 unless specified. The optional BF16 cache is 96 MiB.
Exclude the first model run. CPU uses two warm runs, GPU five. Simulation
trials and intervals are recorded in [short](short/times.csv) and
[long](long/times.csv) schedules. Run simulation_placement.py separately
after the long measurements on each host.

Build the qwen4 example in isolated targets at 7cae2a4, 3f466bb and
4d00e49 with features cuda,qwen4. From the repository root on black run

```sh
dir=benchmarks/stress/v0.6.0
python3 "$dir/interleave.py" "$wide" "$v240" "$v241" "$v243" > "$dir/interleave.csv"
REVERSE=1 python3 "$dir/interleave.py" "$wide" "$v240" "$v241" "$v243" > "$dir/reverse.csv"
python3 "$dir/review.py"
```

The review compares archived numerical results exactly and reports paired
timing changes. The strict long release check remains independent and
returns nonzero for the 48 failures.

SHA-256 inputs

```text
087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8  Granite GGUF
6685693621eac8f97e2640a9d4ae6f3d75283398489d3d460ff8fb484654bb1a  Granite tokens
9e8b1c2e385989f245d2112fbdd09c8660554ebeb80cfc1dcb25ae60d5b9b77f  Wide test.safetensors
80577fb475cddcc635cc389137fdbe3a3aebba62deb74eb0b051efc68756423f  wind initial.bin
ff2f05a8c7933793b9420cd12dbe2789984aae134183063335dd36148faed083  weather initial.npz
```
