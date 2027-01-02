# Shared CUDA weights for concurrent C graph calls

The CUDA C API uses one immutable allocation for each weight identity and
descriptor in the selected device context. First use reserves storage
before upload and publishes the buffer only after the copy finishes.
Concurrent readers bind the completed allocation on their own stream.
A query retains its weight entries until the stream drains, including
on cancellation or unwinding. The cache can reclaim idle entries under
pressure. Releasing a model drops its ownership, and the last owner
releases the cached weight. Cache keys must identify identical bytes.
Models loaded independently from host data get distinct keys.

The queue budget is 2 GiB, with up to 512 MiB of shared weights and two
768 MiB worker reservations. Both allocations and active leases charge
the same ledger. Reserved inputs are pinned and charged once, even when
both plans read them. Worker-local caching remains available for weights
that do not qualify, such as partial words or banks larger than the
shared budget. The legacy CUDA allowance remains 2 GiB. Driver pools
and context memory are outside this logical accounting.

## Measurement

Use the same dense graph, ClickHouse binary inputs, P-core set and
RTX 4070 Ti SUPER as the [#273 queue baseline](queue.md).
Each request checks the output checksum and has one matching GPU graph
trace record. Sweep 1, 2, 4, 8, 16 and 32
callers for six seconds per level. The follow-up alternates revision
order, using two rounds for TE at two callers and ClickHouse at 1, 2
and 4 callers. NVML memory is sampled per process and includes context
memory, so the allocator can hide changes in logical occupancy.

The weight transfer test starts fresh processes at two callers. In this
graph the 512 × 512 Float32 weight is the only 1 MiB host-to-device
payload. Inputs use 2 MiB. The C ABI run records actual CUDA copies with
Nsight Systems. The instrumented ClickHouse binary exited with an illegal
instruction in its startup interposer when launched under Nsight. The
ClickHouse measurement instead records successful copies at the CUDA
upload call sites in two private relinks. Keep these measurements
separate from throughput.

## Dense graph throughput

| Path | Clients | QPS, #273 → #274 | p95 ms, #273 → #274 | GPU %, #273 → #274 | Peak VRAM MiB, #273 → #274 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C ABI | 1 | 756 → 756 | 1.36 → 1.35 | 84.6 → 83.9 | 274 → 274 |
| C ABI | 2 | 1053 → 1032 | 1.95 → 2.21 | 97.2 → 94.3 | 274 → 274 |
| C ABI | 4 | 1025 → 1033 | 4.06 → 4.04 | 93.8 → 95.0 | 274 → 274 |
| C ABI | 8 | 1031 → 1037 | 7.91 → 7.91 | 95.7 → 95.5 | 274 → 274 |
| C ABI | 16 | 1032 → 1011 | 17.00 → 17.10 | 94.5 → 92.9 | 274 → 274 |
| C ABI | 32 | 1014 → 1009 | 32.73 → 33.00 | 93.5 → 91.9 | 274 → 274 |
| ClickHouse | 1 | 322 → 319 | 3.33 → 3.30 | 37.5 → 36.0 | 274 → 274 |
| ClickHouse | 2 | 536 → 515 | 4.02 → 4.18 | 50.5 → 47.2 | 274 → 274 |
| ClickHouse | 4 | 1034 → 1010 | 4.16 → 4.17 | 96.1 → 94.2 | 274 → 274 |
| ClickHouse | 8 | 1010 → 1014 | 8.20 → 8.13 | 93.8 → 94.4 | 274 → 274 |
| ClickHouse | 16 | 991 → 989 | 17.61 → 17.60 | 92.4 → 92.4 | 274 → 274 |
| ClickHouse | 32 | 984 → 985 | 34.20 → 34.11 | 90.2 → 91.4 | 274 → 274 |

The [full sweep](shared.csv) also records mean wait, processing time and peak RSS.

## Cold weight transfers

| Path | 1 MiB weight copies #273 → #274 | Weight transfer #273 → #274 |
| --- | ---: | ---: |
| TE C ABI | 2 → 1 | 2 MiB → 1 MiB |
| ClickHouse | 2 → 1 | 2 MiB → 1 MiB |

[Transfer totals](shared-transfers.csv) measure the weight independently
of input traffic. Peak process VRAM still sampled at 274 MiB throughout
the performance sweep. At this weight size the 1 MiB logical saving
does not change the observed CUDA pool high-water mark.

## Two callers

The [alternating control](shared-paired.csv) puts ClickHouse #273 at
539 and 553 QPS and #274 at 517 and 565 QPS. The mean across these two
rounds changed from 546 to 541 QPS. ClickHouse p95 changed from
3.97 and 3.95 ms to 4.21 and 4.07 ms. The queue wait averaged below
1 µs in every run. GPU activity stayed around 47–52%. The shared cache
did not recover the two-caller throughput seen in the [serial repeat](repeat-serial.csv)
of #272 (704 QPS). These runs do not isolate why the GPU is idle.

TE alone reached 1,052 and 1,027 QPS on #273 and 1,025 and 1,061 QPS
on #274. Both streams are in use at two callers in this workload.

## Reproduce

Use the [queue benchmark instructions](queue.md#reproduce), applying
`shared-trace.patch` on the new revision. Run the same time and level
settings against the saved #273 binary and the shared-weight build.
Use fresh server data directories. Profile the C ABI wrapper under
`nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite`
with two callers. Store the exports as `trace-REVISION-c/run.sqlite`.
For ClickHouse, run `trace-weight-copies.py` in disposable sources of
both revisions before building and relinking. Run two clients, retain
the server log as `audit-REVISION/server.log`, and aggregate both kinds
of transfer data with `python3 shared-transfers.py DIRECTORY`.

The existing CUDA cancellation probe checks valid retries after aborted
requests. The queue reservation test holds a retained weight across a
cancelled execution, checks that the running lease continues to charge
its reservation until drain, then uses the released budget. The C
lifetime probe checks that two callers leave one retained bank and that
model release returns retained bytes to zero.
