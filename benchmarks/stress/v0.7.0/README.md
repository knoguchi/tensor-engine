# v0.7.0 release review

Use the [lower-load black rerun](idle/README.md) for release timing. The original run below documents contention.

The candidate is develop at `12233b0` (#262), before the package version
change. The reference is the [v0.6.0 archive](../v0.6.0/README.md) from
#244. Both use Apple M4 Pro CPU and Metal, and black CPU and RTX 4070 Ti
SUPER CUDA. All black measurements use logical P-core 8. The GGUF, packed
Granite weights, token list, Qwen4 Wide weights and simulation initial
conditions matched the reference hashes on both machines.

## Numerical results

The short release check passed. **The strict long check failed.** Running
`python3 benchmarks/stress/v0.7.0/review.py` compares the archives without
changing any release tolerance.

| Check | Observations | Change since v0.6.0 |
| --- | --- | --- |
| [Short trajectories](short/errors.csv) | 312 comparisons, all within tolerance | All maxima identical |
| [Long trajectories](long/errors.csv) | 624 comparisons, 48 outside tolerance | Same pairs, fields, steps, maxima and tolerances |
| [Mass and water](long/drift.csv) | 16 checkpoints, absolute relative drift below 0.0001 | Identical |
| [Predictions](long/predictions.csv) | 16 ordered sequences reused across both reports | Identical per backend |
| [Placement](long/placement.csv) | 20 stage and backend pairs | Identical, zero CPU operations in GPU stages |

All 384 long wind comparisons have zero maximum error. The [48 weather
exceptions](long/failed-checkpoints.csv) occur at steps 1800 (17) and
2400 (31). The first recorded exception is potential temperature on Mac
CPU vs Metal, 0.0119934 K against 0.01 K. Sampling every 600 steps limits
onset detection. Preserve the [model stability investigation](../../performance/cross-platform/weather-instability/mac-numpy64-events.csv)
and disclose these errors.

Granite 128 CUDA direct and replay differ from CPU at positions 11 and
110 (zero based), as before. Granite 4096 has a direct CUDA reference
and no CPU measurement. Qwen4 agrees across TE backends. The separate
llama.cpp discrepancy is outside this comparison.

## Saved measurements

Warm medians in prefill / decode tokens per second, then milliseconds
per trajectory. CUDA Granite uses replay. Both direct and replay timings
are in the [comparison](comparison.csv), where positive changes mean
longer elapsed time. Range overlap is descriptive only.

| Workload | Mac CPU | Metal | black CPU | CUDA |
| --- | ---: | ---: | ---: | ---: |
| Granite 128 | 25.9 / 10.9 | 3,460 / 172 | 22.7 / 13.3 | 28,175 / 746 |
| Granite 4096 | — | 3,089 / 122 | — | 71,251 / 438 |
| Qwen4 Wide 32 | 111 / 84 | 8,897 / 730 | 104 / 81 | 13,706 / 830 |
| Qwen4 Wide 128 | 111 / 84 | 15,648 / 493 | 99 / 76 | 51,928 / 1,262 |
| Wind 256 | 199 | 59 | 213 | 55 |
| Wind 4096 | 3,140 | 796 | 7,019 | 565 |
| Weather 1200 | 2,510 | 2,091 | 3,366 | 2,876 |
| Weather 2400 | 4,916 | 4,004 | 6,146 | 5,853 |

[Short trials](short/trials.csv) · [Long trials](long/trials.csv) ·
[Short ranges](short/timings.csv) · [Long ranges](long/timings.csv) ·
[Long counters](long/counters.csv) · [Changed counters](counter-changes.csv)

The only changed counter was Granite CUDA preparation time. Replay setup
went from 4.00 to 4.91 ms at 128 and 3.41 to 4.92 ms at 4096, one
observation per shape. Wind and weather peak device allocations stayed
at 4,521,984 and 491,520 bytes on each GPU. Qwen4 pool high water marks
at 128 stayed at 350,180,016 bytes on Metal and 361,651,712 on CUDA.
These are scoped allocator counters. They exclude process-wide overhead.

## Same-host controls

The first Mac pass overlapped models and simulations. The archive uses
a sequential rerun. All four long Mac snapshot files matched the first
pass byte for byte. Placement probes ran separately and verified the
uninstrumented snapshots. On black, a concurrent VM consumed several CPU
cores and the host was swapping during the first model runs. CPU affinity
alone cannot isolate shared memory bandwidth or cache effects.

For [controls](controls.csv), the retained #244 binaries and static
libraries ran alongside the candidate in separate processes. The
[summary](control-summary.csv) compares medians of process medians.
LLM processes discard one cold trial. Each simulation control measures
one long trajectory after warm-up. Each group checks the prediction
sequence within and across revisions. Simulation correctness is checked
in the full reports above.

- The standard control ran old, new, new, old. Black CPU wind showed
  +68.24% elapsed time against the archive but +1.07% in this control.
  The corresponding CPU weather differences were +35.86% and −1.01%.
  CUDA wind and weather were within 1% in this control.
- The dedicated Qwen4 control repeated that order five times on each GPU
  (ten processes per revision and shape, five warm trials per process).
  Metal 128 prefill and decode took 2.78% and 1.46% less time, respectively.
  The initial +55.19% and +34.14% differences did not persist.
- CPU Granite uses one old and one new process with two warm trials each.
  Treat those estimates as low confidence. Mac decode went from 11.00 to
  10.54 seconds for 128 tokens in this control.

### CUDA Qwen4 at 128 tokens

The ten-process control showed +7.07% prefill time and +21.42% decode
time. Both binaries had slow and fast runs. A [follow-up](contention.csv)
alternated which revision ran first across 16 pairs, using one cold and
20 warm trials per process. The median within-pair elapsed time change
was −0.46% for prefill and −0.72% for decode. The candidate was slower
in seven of 16 pairs for each phase. Predictions matched throughout.

Logical CPU 9 shares a physical core with benchmark CPU 8. The driver
sampled CPU 9 activity over the entire process, including startup.
Median time for 16 decode tokens in the observed load groups was

| Sibling activity | #244 | Candidate |
| --- | ---: | ---: |
| 0–32% | 12.74 ms (3 processes) | 12.50 ms (2 processes) |
| 94–100% | 20.12 ms (13 processes) | 20.01 ms (14 processes) |
| All | 19.94 ms | 19.94 ms |

The large difference did not hold in the longer comparison. The association
with sibling load affects both revisions. Few observations cover low load.
Check both logical CPUs before setting an idle-host performance target.
CPU Granite on black also varied substantially. Its one-pair control
favored the candidate, with insufficient evidence to claim a speedup.

## Reproduction

Follow the [two-host procedure](../README.md) with the same model paths,
CPU affinity and both trajectory lengths. Use the #244 archive as the
historical reference. Keep the original exit status for each release
report. Combine the two placement CSV files under one header, Mac first.

For the separate controls, set `OLD` to a built #244 tree. Run from the
candidate workspace after the full measurements, with `WIDE` and
`GRANITE_GGUF` exported. Write the CSVs into a separate directory, copy
both sets to one machine and pass that directory to `review.py` to
regenerate the control archive.

```sh
host=mac
pin=
# On black set host=black and pin=benchmarks/performance/on-black
script=benchmarks/stress/v0.7.0/control.py
$pin python3 -B "$script" "$OLD" > "$host-control.csv"
$pin python3 -B "$script" "$OLD" qwen > "$host-qwen.csv"
$pin python3 -B "$script" "$OLD" granite > "$host-granite.csv"
for n in 2 3 4 5; do
    $pin python3 -B "$script" "$OLD" qwen > "$host-qwen$n.csv"
done
```

On black, run the [sibling activity probe](contention.py) separately.

```sh
benchmarks/performance/on-black python3 -B benchmarks/stress/v0.7.0/contention.py "$OLD" > contention.csv
```
