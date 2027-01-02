# Device cache for immutable weight blocks

The host policy compacts resident IDs and uploads the selected bank on
every call. The device policy keeps eight 64 KiB slots and patches only
misses. Both use the same 512 KiB host LRU and the same product on each
machine. The MX250 uses a new Pascal control implementation of resident
compaction and the same direct product for both policies. CUDA and Metal
use grouped graph execution with resident inputs.

## Median elapsed time in microseconds

Each pair shows host policy → device policy. Cold starts with empty TE
caches. Warm repeats all eight blocks. Half replaces four. Replace evicts
and fills all eight. The device hit rates are respectively 0%, 100%, 50%
and 0% of distinct IDs. The host policy has no device hits.

| Machine | Rows | Cold | Warm | Half | Replace |
| --- | ---: | ---: | ---: | ---: | ---: |
| M4 Pro Metal | 32 | 783.0 → 591.0 | 379.3 → 358.0 | 345.0 → 320.7 | 336.0 → 358.2 |
| M4 Pro Metal | 512 | 372.2 → 339.3 | 323.0 → 307.0 | 286.8 → 311.4 | 312.0 → 326.5 |
| M4 Pro Metal | 2048 | 400.4 → 394.5 | 359.5 → 344.8 | 415.7 → 407.7 | 443.5 → 460.8 |
| black RTX 4070 Ti SUPER | 32 | 117.0 → 117.4 | 93.2 → 40.2 | 102.1 → 80.7 | 112.2 → 114.8 |
| black RTX 4070 Ti SUPER | 512 | 147.5 → 148.9 | 122.2 → 66.0 | 132.7 → 109.0 | 149.1 → 155.7 |
| black RTX 4070 Ti SUPER | 2048 | 250.1 → 252.8 | 218.8 → 156.7 | 228.3 → 210.6 | 240.2 → 256.1 |
| vostro MX250 | 32 | 404.0 → 399.0 | 356.3 → 90.7 | 377.8 → 284.9 | 394.8 → 456.9 |
| vostro MX250 | 512 | 1393.9 → 1397.9 | 1353.6 → 567.5 | 1365.7 → 993.5 | 1366.3 → 1473.4 |
| vostro MX250 | 2048 | 4108.8 → 4096.3 | 4055.1 → 1841.0 | 3998.6 → 2885.6 | 4014.1 → 4201.8 |

Full reuse reduced median time in every case. Full replacement saved no
weight traffic and increased time by 2.3–15.7%. Directory lookup and
potentially noncontiguous writes add work. At 50% reuse Metal was 8.6%
slower for 512 rows. Keep host selection available for low reuse. Cold
uses the same compaction and bulk upload on this fixture. Treat differences
there, particularly the first Metal series, as timing variation unless
confirmed with additional runs.

## Logical traffic and memory

The following numbers apply to all three devices. Each request additionally
downloads 512 bytes per row for the output. ID bytes include both directions.
Logical copies on unified memory do not measure physical bus traffic.
Backend control flags (including the Pascal product status word) are excluded.

| State | File KiB either policy | Weight KiB host → device policy | ID bytes host → device policy | Host peak KiB host → device policy |
| --- | ---: | ---: | ---: | ---: |
| Cold | 512 | 512 → 512 | 36 → 36 | 1024 → 1024 |
| Warm | 0 | 512 → 0 | 36 → 40 | 1024 → 512 |
| Half | 256 | 512 → 256 | 36 → 72 | 1024 → 768 |
| Replace | 512 | 512 → 512 | 36 → 104 | 1024 → 1024 |

Both policies reached the same live GPU payload peak of 557,316, 1,052,676
and 2,637,828 bytes for 32, 512 and 2048 rows. The cache holds 524,288
bytes between requests until cleared or dropped. GPU peak takes the larger
of lookup (including a primed bank) and product payloads, including original
IDs and features. Host peak covers tracked cache and staging. These exclude
fixture setup, priming inputs, driver allocations and process overhead.

## Reproduce

Run [the hardware test](../../../tensor-engine/tests/device_weight_blocks.rs)
independently on each host. Generate the same local file of 24 Float32
128 × 128 matrices. Select one per vector using resident UInt32 IDs.
Each trial resets and primes the requested state before timing. The interval
includes selection, file reads through the OS page cache, uploads, product
execution and output download. The test checks every output against the CPU
after timing. It also checks invalid IDs, concurrent readers, eviction,
clear, cancellation during a read and retry. Discard one warmup per case,
alternate policy order and retain seven samples.

```sh
cargo test --release --locked -p tensor-engine --features metal --test device_weight_blocks -- --ignored --nocapture --test-threads=1
# Build once on black. Use the executable path printed by Cargo for BIN.
cargo test --release --locked -p tensor-engine --features cuda --test device_weight_blocks --no-run
benchmarks/performance/on-black "$BIN" --ignored --nocapture --test-threads=1
# Copy only the executable to vostro and run it locally there.
./blocks252 --ignored --nocapture --test-threads=1
```

Black ran on P-core CPU 8. From this directory, run
`python3 report.py mac.log black.log vostro.log` with captured logs or
`python3 report.py` to regenerate [medians](medians.csv) from the
[504 saved trials](trials.csv). Python 3.10 or later is required.
