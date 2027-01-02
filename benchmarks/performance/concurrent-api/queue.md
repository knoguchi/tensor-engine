# Concurrent C ABI CUDA graphs

A CUDA device selected through the C ABI runs synchronous host graphs
with shared inputs through QueryQueue. The queue leases one of two
engine-owned CUDA streams with FIFO admission. A worker keeps its model
cache and borrowed tensors on the caller's thread until the graph and
readback finish. Device replacement and model cleanup wait for leases.
External streams, resident graph calls and checked execution continue
through their original entry points.

Each of the two workers has a 1 GiB logical allowance. The legacy
path retains 2 GiB of the previous 4 GiB default. Per-worker caches can
keep two copies of the same weights. The limits do not include CUDA
context or driver allocator overhead. Shared allocations across streams
are a separate roadmap item.

## Measurement

RTX 4070 Ti SUPER on black, logical P-core CPUs 0–15, and the same
ClickHouse-fixed-array GPU build used for the [serial baseline](README.md).
The dense workload uses 32 matrix products. The smaller workload uses
one product with the same input shape and checksum. Run each level for
six seconds, with three warm calls per client and a final drain. Compare
dense measurements to the saved twelve-second #272 results. The separate
serial sweep for the smaller graph uses the same six-second duration.

The queue benchmark patch records time until worker acquisition and time
inside the worker body. This measures queue wait, which replaces the
graph mutex wait in the dense baseline. It excludes model maintenance
and device configuration waits. The inherited `lock_busy_pct` CSV field
is the sum of worker times divided by elapsed time. It can exceed 100%
with two workers. GPU utilization is device-wide and memory is sampled
per process. Each request checks its checksum and is matched by a
successful GPU graph record.

## Dense workload results

The saved mutex baseline and new queue runs use the same graph, SQL
shape, P-core affinity and GPU. At 32 clients both paths gained about
41% throughput and reduced p95 latency by about 27–30%. Summed worker
time reached 197% of wall time on TE at two clients and ClickHouse at
four clients. Average device-wide utilization reached 97% and 96%
respectively. Per-process peak VRAM rose from 254 to 274 MiB.

| Path | Clients | QPS, serial → queue | p95 ms, serial → queue | Mean wait ms, serial → queue | GPU %, serial → queue | Peak RSS MiB, serial → queue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C ABI | 1 | 759 → 756 | 1.34 → 1.36 | 0.00 → 0.00 | 84.5 → 84.6 | 440 → 447 |
| C ABI | 2 | 743 → 1053 | 2.77 → 1.95 | 1.33 → 0.00 | 82.5 → 97.2 | 445 → 452 |
| C ABI | 4 | 732 → 1025 | 5.57 → 4.06 | 4.07 → 1.94 | 81.6 → 93.8 | 450 → 457 |
| C ABI | 8 | 723 → 1031 | 11.29 → 7.91 | 9.65 → 5.79 | 80.5 → 95.7 | 459 → 467 |
| C ABI | 16 | 724 → 1032 | 22.76 → 17.00 | 20.66 → 13.55 | 80.7 → 94.5 | 479 → 485 |
| C ABI | 32 | 717 → 1014 | 46.53 → 32.73 | 43.15 → 29.52 | 79.5 → 93.5 | 517 → 521 |
| ClickHouse | 1 | 351 → 322 | 3.15 → 3.33 | 0.00 → 0.00 | 39.9 → 37.5 | 728 → 735 |
| ClickHouse | 2 | 704 → 536 | 2.99 → 4.02 | 0.15 → 0.00 | 79.4 → 50.5 | 733 → 740 |
| ClickHouse | 4 | 742 → 1034 | 5.77 → 4.16 | 2.98 → 0.59 | 82.0 → 96.1 | 743 → 750 |
| ClickHouse | 8 | 755 → 1010 | 11.36 → 8.20 | 8.30 → 4.56 | 82.9 → 93.8 | 760 → 769 |
| ClickHouse | 16 | 705 → 991 | 23.35 → 17.61 | 19.95 → 12.63 | 78.8 → 92.4 | 799 → 808 |
| ClickHouse | 32 | 697 → 984 | 46.80 → 34.20 | 42.97 → 28.99 | 78.3 → 90.2 | 876 → 886 |

The first low-concurrency ClickHouse sweep was slower than the saved
baseline. A repeat with both binaries in the same session gave 343 → 340
QPS at one client, 704 → 604 at two and 705 → 1,037 at four. At two
clients, queue admission wait was under 1 µs while GPU activity fell from
79% to 57%. The observed 14% loss at this point persists in the repeat.
See the [serial](repeat-serial.csv) and [queued](repeat-queue.csv) results.

## One-product graph results

| Path | Clients | QPS, serial → queue | p95 ms, serial → queue | Mean wait ms, serial → queue | GPU %, serial → queue | Peak RSS MiB, serial → queue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C ABI | 1 | 1669 → 1715 | 0.67 → 0.63 | 0.00 → 0.00 | 50.2 → 51.1 | 440 → 448 |
| C ABI | 2 | 1602 → 2484 | 1.33 → 0.86 | 0.60 → 0.00 | 47.3 → 71.6 | 446 → 454 |
| C ABI | 4 | 1588 → 2536 | 2.65 → 1.66 | 1.87 → 0.77 | 47.1 → 73.1 | 450 → 459 |
| C ABI | 8 | 1578 → 2488 | 5.30 → 3.37 | 4.41 → 2.39 | 46.8 → 72.9 | 459 → 468 |
| C ABI | 16 | 1572 → 2408 | 10.61 → 7.07 | 9.51 → 5.81 | 46.5 → 70.0 | 477 → 487 |
| C ABI | 32 | 1576 → 2317 | 20.91 → 14.31 | 19.62 → 12.95 | 47.2 → 67.8 | 516 → 526 |
| ClickHouse | 1 | 482 → 455 | 2.34 → 2.42 | 0.00 → 0.00 | 14.9 → 13.7 | 720 → 735 |
| ClickHouse | 2 | 992 → 873 | 2.17 → 2.56 | 0.10 → 0.00 | 30.2 → 25.8 | 724 → 740 |
| ClickHouse | 4 | 1451 → 1835 | 2.93 → 2.48 | 0.90 → 0.10 | 44.3 → 56.1 | 734 → 749 |
| ClickHouse | 8 | 1449 → 2250 | 5.74 → 4.10 | 3.64 → 1.41 | 44.8 → 67.4 | 753 → 768 |
| ClickHouse | 16 | 1440 → 2110 | 11.67 → 8.33 | 9.19 → 5.32 | 44.6 → 63.7 | 791 → 807 |
| ClickHouse | 32 | 1451 → 1932 | 22.86 → 18.13 | 20.10 → 14.14 | 44.6 → 58.6 | 868 → 898 |

Peak VRAM was 254 MiB with the serial path and 274 MiB with the queue at each client count. The measured increase includes the second stream and separate allocation pools.

## Reproduce

Follow the [serial setup](README.md#reproduce) with the queued revision
and `queue-trace.patch` instead of `trace.patch`. Use fresh directories for
ClickHouse instances. Run `server.sh ch 6` and `run.py c c 6` with the
environment from the serial setup. Set `TE_BENCH_SMALL=1` for the
one-product sweep. Use the original binary and C library from the
serial build to collect the control for the smaller workload.

Build the queued benchmark wrapper with `-DTE_QUEUE_TEST` and run
`cancel.py` in its directory with CUDA enabled and the trace file set.
It checks pre-cancellation, one-shot handle reuse, concurrent
cancellation and successful retries. The Rust queue tests verify that
a waiting cancellation leaves the FIFO without dispatching and that a
running cancellation keeps its reservation until work drains.
