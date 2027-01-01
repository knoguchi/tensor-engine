# Selected weight blocks

[Results](results.csv) compare a single full-bank read with `WeightBlocks::select`
on an M4 Pro and an RTX 4070 Ti SUPER. The same Float32 graph selects 64
matrices for 32 vectors with two choices each. All results matched an
independent scalar product exactly. The inputs are small dyadic fractions
so that accumulation is exact. The first profile in each case verifies a
selected product on the GPU with no CPU rows.

Each block is a contiguous 256 × 256 matrix of 256 KiB. The bank contains
32 matrices (8 MiB). Each request visits its distinct IDs in permuted order
with repetitions. Stride is the spacing between sorted IDs. The host cache
holds eight blocks (2 MiB). The staging budget fits the distinct set.

| Unique blocks | ID stride | Metal full → cold → warm (ms) | CUDA full → cold → warm (ms) | Physical MiB full → cold → warm |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | 8.24 → 3.69 → 0.65 | 6.51 → 0.61 → 0.09 | 8 → 0.5 → 0 |
| 8 | 4 | 7.30 → 10.99 → 0.94 | 6.35 → 2.26 → 0.29 | 8 → 2 → 0 |
| 8 | 1 | 8.04 → 4.15 → 0.62 | 6.08 → 1.71 → 0.28 | 8 → 2 → 0 |
| 32 | 1 | 7.13 → 7.68 → 6.32 | 6.28 → 6.74 → 5.54 | 8 → 8 → 6 |

On the Mac, eight separate cold reads took longer than reading the whole
bank. Eight adjacent blocks require one range read. Selecting the entire
bank cold costs extra cache copies and increases host weight peak from
8 to 10 MiB. Prefer a direct full read for dense one-off requests.

## Cache and retry

- **full** reads all weights into a new buffer and uses the original IDs.
- **cold** starts with an empty cache and reads adjacent misses together.
- **retry** injects an error 4 KiB into the middle block of the selected
  set on a previous attempt. Successful disjoint reads survive. For 2 and
  8 scattered blocks the retry reads 256 KiB and 1 MiB respectively.
  A failed contiguous range contributes no cache entries, so a retry
  rereads that entire range. The failed attempt is outside the timer.
- **warm** starts after a successful selection. For 32 blocks the eight
  cached hits are copied first, then 24 misses are read in one range.
  Host hits still require GPU uploads.

[Runtime tests](../../../tensor-engine-runtime/tests/weight_blocks.rs)
also check cancellation, repeated failures, eviction, bounds and duplicate IDs.

## Method

The [hardware test](../../../tensor-engine/tests/weight_blocks.rs) creates
and syncs a private file on the host filesystem. For every sample it prepares
the file descriptor using F_NOCACHE with read-ahead disabled on macOS or
POSIX_FADV_DONTNEED and POSIX_FADV_RANDOM on Linux. These are hints.
Physical reads are process-level deltas around selection only, from
proc_pid_rusage or /proc/self/io. They can include unrelated process I/O.
Here their medians matched the requested bytes in every case.

Time is the median of seven trials after one warmup, including allocation,
reads, compaction, transfers, GPU execution and readback. Counter queries,
file preparation and graph resolution are outside the timer. Host peak
counts staged and cached weight payload, excluding IDs, metadata, activations,
results, driver allocations and filesystem cache. GPU peak counts session
allocations. Metal transfer counts are logical bytes on unified memory.

Run each command on the matching host. TE_DISK_DIR defaults to the home
directory. Choose a local disk filesystem, avoiding tmpfs.

```sh
cargo test --release --locked -p tensor-engine --features metal --test weight_blocks -- --ignored --nocapture --test-threads=1
benchmarks/performance/on-black cargo test --release --locked -p tensor-engine --features cuda --test weight_blocks -- --ignored --nocapture --test-threads=1
```

The black wrapper pins the host thread to P-core CPU 8.
