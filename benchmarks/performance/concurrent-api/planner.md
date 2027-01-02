# Calibrated CPU and GPU placement through the C ABI

Select a CUDA device with `TE_C_ABI_COSTS` set to a calibration table.
Ordinary synchronous host graph calls with shared inputs now pass the
table to the same `DeviceSession` placement planner used from Rust. The
planner compares execution and transfer prices with live weight residency
and the worker's memory budget. Shapes without full calibration retain
ordinary placement. The queue admits work before this decision. Admission
time is outside the placement cost.

Hot shared weights supply resident input aliases. Cold keyed weights are
fetched when a GPU operation first requests them. This avoids uploading
a weight when all its consumers run on CPU. The shared reservation
remains pinned through stream completion.

## Measurement

Run on black's RTX 4070 Ti SUPER with logical CPUs 0–15 and an isolated
ClickHouse-fixed-array server. The dense case matches [#274](shared.md)
with 1,024 rows and 32 chained Float32 products. The smaller case has
one row and one 512 × 512 product. Each row reads an identity bank and
the benchmark verifies its output checksum. The cost table comes from
the [saved #81 measurements](../history/costs-pr81/costs.json) on the
same host and GPU. GPU resident time comes from the measured resident
median. For each exact transfer size take the median of the applicable
median samples. The original calibration driver differs from the driver
used in this run.

The [measurement patch](planner-trace.patch) records actual CPU and GPU
steps and host-to-device and device-to-host payload bytes. It logs once
per successful graph call in addition to queue and worker timings. The
sweep uses six seconds after warmup at 1, 2, 4, 8, 16 and 32 callers.
The two-client repeat alternates calibrated and ordinary placement in
the same executable. The one-row test compares both modes at 1, 2 and 4
callers. Transfer figures exclude the warmup and include payloads only.

## Dense graph results

All measured dense calls selected 32 GPU operations. The ordinary
placement controls also ran all 32 on CUDA. Warm transfer stayed
at 2 MiB in each direction per call.

| Path | Callers | QPS #274 saved → #275 | p95 ms #274 saved → #275 |
| --- | ---: | ---: | ---: |
| c | 1 | 756 → 786 | 1.35 → 1.30 |
| c | 2 | 1,032 → 1,089 | 2.21 → 1.87 |
| c | 4 | 1,033 → 1,066 | 4.04 → 3.90 |
| c | 8 | 1,037 → 1,069 | 7.91 → 7.60 |
| c | 16 | 1,011 → 1,065 | 17.10 → 16.08 |
| c | 32 | 1,009 → 1,059 | 33.00 → 31.34 |
| ch | 1 | 319 → 485 | 3.30 → 2.14 |
| ch | 2 | 515 → 722 | 4.18 → 2.98 |
| ch | 4 | 1,010 → 1,068 | 4.17 → 3.81 |
| ch | 8 | 1,014 → 1,064 | 8.13 → 7.61 |
| ch | 16 | 989 → 1,040 | 17.60 → 16.88 |
| ch | 32 | 985 → 1,041 | 34.11 → 32.09 |

The archived comparison improved across both paths. The alternating
two-caller control isolates the planner switch in the same executable.
TE averaged 1,081 QPS with ordinary placement and 1,074 QPS with
calibration. ClickHouse averaged 730 and 722 QPS respectively. Both
modes selected the same placement and payload. The increase against the
saved #274 values also appeared in the control and cannot be attributed
to the Cost Model. The archived two-client ClickHouse drop did not
reproduce in this session with either setting.

## One-row result

The calibrated planner put the one-product graph on CPU and issued zero
uploads or downloads. The ordinary placement control used one GPU
operation with 2 KiB uploaded and 2 KiB downloaded per warm call.

| Path at two callers | QPS, ordinary → calibrated | p95 ms, ordinary → calibrated |
| --- | ---: | ---: |
| TE C ABI | 72,385 → 137,491 | 0.037 → 0.017 |
| ClickHouse | 2,471 → 2,513 | 0.861 → 0.844 |

The [full results](planner.csv) include placement and transfers per
request. The large throughput gain in the direct C ABI is smaller in
ClickHouse because the measured HTTP and SQL round trip is much longer
than the graph execution.

## Reproduction

Use the [private CUDA build and ClickHouse relink](queue.md#reproduce)
with `planner-trace.patch` applied to a disposable checkout. To rebuild
the calibration and check collected logs, run from the repository root.

```sh
d=benchmarks/performance/concurrent-api
python3 -B "$d/calibration.py" benchmarks/performance/history/costs-pr81/costs.json >"$d/black.costs"
python3 -B "$d/planner-results.py" RESULTS_DIRECTORY
```

Use [planner-bench.sh](planner-bench.sh) or the same `server.sh` and `run.py` in
fresh run directories. Set `TE_C_ABI_COSTS` to the absolute path of
`black.costs` for calibrated trials. Set `TE_BENCH_SMALL=1 TE_BENCH_ROWS=1`
for the one-row trial. The result layout is `dense`,
`paired/ROUND-MODE` and `tiny/MODE` with `c` and `ch` below each run.
