# Storage selection from resident indices

[Trials](trials.csv) · [Medians](medians.csv) · [Hardware test](../../../tensor-engine/tests/common/resident_weights.rs) · [Runtime API](../../../tensor-engine-runtime/docs/memory-management.md#select-from-resident-indices)

Starting at v0.6.0 (dcd64db), compare the existing host selection API
and the new opt-in resident path in the same build. Both start with the
same resident features and GPU TopK output, fetch the same immutable
weights and return the complete product to the host. Each path matched
an independent CPU product exactly, including output order, across all
24 cases on each backend. The fixture uses small dyadic values.

## What changed

The host path downloads all P UInt32 IDs, calls `WeightBlocks::select`
and uploads P ranks. The resident path builds a bitmap in one GPU
workgroup, orders the set bits and writes a rank for every input. It
downloads one count and U distinct IDs. The host cache still needs to
inspect those IDs, including hits. The rank tensor feeds the selected
matrix product directly. Both methods use the same bounded host cache
and combine adjacent misses into a single file read.

The bitmap covers 4,096 IDs per CUDA page and 8,192 per Metal window.
The kernels skip empty ranges and rescan the request for each occupied
range. Many widely separated IDs can therefore be expensive. No buffer
scales with the entire bank when the request is smaller. Device scratch
including the rank output is 4 × (P + min(P, bank size) + 1) bytes.

## Warm host cache

Each row selects two matrices per vector from eight distinct blocks at
stride four. Time in microseconds includes selection, reads, weight
upload, product and final readback. Index bytes include both directions.
The last column includes the original IDs, features, ranks and graph
workspace. It was identical on both paths and both devices.

| Rows | Metal host → resident µs | CUDA host → resident µs | Index bytes host → resident | Peak device bytes |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 267 → 432 | 295 → 300 | 512 → 36 | 2,195,972 |
| 512 | 480 → 570 | 433 → 435 | 8,192 → 36 | 3,678,212 |
| 2,048 | 791 → 869 | 935 → 908 | 32,768 → 36 | 8,421,380 |
| 8,192 | 3,824 → 3,731 | 2,835 → 2,734 | 131,072 → 36 | 27,394,052 |
| 16,384 | 5,062 → 5,065 | 10,677 → 10,636 | 262,144 → 36 | 52,690,948 |

The largest reduction is in index traffic. At 16,384 rows total
logical transfers fell from 35,913,728 to 35,651,620 bytes, only 0.73%.
The 2 MiB weight upload and 32 MiB output download dominate. CUDA
selection alone fell from 387 to 171 µs. Metal selection rose from
220 to 290 µs. The extra dispatch and producer wait have a cost even
on shared memory. At 32 rows Metal selection rose from 70 to 173 µs
and end-to-end time rose 61.6%. Keep the host path available. These
measurements do not establish a universal switching threshold.

## Disk and memory

The 8 MiB bank has 32 Float32 matrices of shape 256 × 256. Each request
gets a fresh 2 MiB LRU cache, a staging limit equal to the selected payload
and an exact compaction budget. The table gives median physical reads in
MiB for both paths on both devices. The source byte counts agreed with
the OS medians. Host peak counts cache and staging payload only.

| Distinct | ID stride | Cold | Warm | Retry | Host peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | 0.5 | 0 | 0.25 | 1 |
| 8 | 4 | 2 | 0 | 1 | 4 |
| 8 | 1 | 2 | 0 | 2 | 4 |
| 32 | 1 | 8 | 6 | 8 | 10 |

Warm starts after a complete request. Retry starts after an injected
short read 4 KiB into the middle block. Earlier successful ranges
survive. A failed contiguous read publishes none of that range.
The failed attempt and cache priming are outside the timer.
Disk latency varies across trials, particularly for cold reads.

Host peaks exclude index containers, allocator overhead and caller
buffers. Device peaks take the larger of selection and graph execution,
including the source IDs held throughout. Graph accounting excludes
driver allocations and on-chip shared memory. The temporary ID list
is released before weight upload, so it never increased the overall
peak here. Transfers are logical payloads, including the final result,
excluding device status flags, driver commands and the common producer.
Metal uses shared memory. These are not physical bus measurements.

## Reproduce

Use a disk-backed directory with sufficient space, the same checkout on
both hosts and no other tests in the process. Mac M4 Pro uses Metal and
black uses an RTX 4070 Ti SUPER, driver 595.112.13, logical P-core 8.
The benchmark alternates path order and records seven samples after
one warmup per case. Initialization, graph resolution, TopK, OS counter
queries and reference checks are excluded. The graph budget is 64 MiB.

```sh
# Mac
TE_DISK_DIR="$PWD/target" cargo test --release --locked -p tensor-engine --features metal --test weight_blocks -- resident:: --ignored --nocapture --test-threads=1 >metal.log 2>&1
# black
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test weight_blocks -- resident:: --ignored --nocapture --test-threads=1 >cuda.log 2>&1
# After collecting both logs
python3 benchmarks/performance/resident-weight-blocks/report.py metal.log cuda.log
```

The saved logs were normalized from separate runs of the smaller cases
and the two largest row counts. The boundary test also covers empty
bitmap pages, repeated IDs, invalid IDs and the top of the UInt32 range.
