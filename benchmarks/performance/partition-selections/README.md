# Partition oversized selections

[All medians](comparison.csv) · [240 trials](trials.csv) · [Hardware test](../../../tensor-engine/tests/device_weight_blocks.rs)

For 17 distinct IDs and fewer than 17 slots, the existing resident cache
rejects the whole request. The test verifies that error on each device.
The timed control supplies consecutive chunks of at most one row per slot
to the existing cache, keeping it across the chunks. This is a caller
workaround that guarantees each chunk fits without reading the IDs back.
It can reload a block evicted by another chunk. More informed chunking
can do better. At 17 slots the control sends the entire selection once.

The new API compacts all IDs once, partitions the sorted distinct list,
packs the matching feature rows on device, executes the same product and
scatters the results by original position. No row permutation travels
through the host. A fitting request skips pack and scatter. Unlike the
persistent cache, the one-shot path starts each request from storage.

## Results

For oversized selections the new API was 1.93–25.19 times as fast as
consecutive chunks. At 513 rows with four slots, the number of products
fell from 129 to 5. Transfers fell from 21,764,148 to 1,376,860 bytes.
The live GPU peak increased from 528,920 to 876,188 bytes because the new
path holds the final output and packed rows on device. Both policies used
262,144 bytes of host staging. Weight budgets are separate from total
device peaks.

When all weights fit, Metal took 0.546 vs 0.342 ms at 97 rows and 0.562
vs 0.380 ms at 513 rows. Keep using the cache in this case. The fitting
paths use different selection algorithms even without pack and scatter.
These measurements do not isolate the cause of that difference.

The table shows medians of five measured trials after one warmup for each
policy. Pairs run from consecutive chunks to distinct-ID partitions.
Transfer includes weight and directory uploads, ID metadata and downloaded
outputs. On Metal these bytes measure logical copies. GPU peak covers live
payloads, including resident inputs, rank buffers, pack workspace, bank,
product payload and the four-byte status allowance. It excludes driver
overhead and inactive pooled allocations. The control downloads each
chunk directly into the matching host output slice.

| Host | Rows | Weight KiB | Time ms | Speedup | Transfer KiB | GPU peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mac | 97 | 64 | 33.224 → 13.331 | 2.49× | 6066.4 → 1136.6 | 113.4 → 193.0 |
| mac | 97 | 256 | 6.054 → 3.138 | 1.93× | 4337.6 → 1136.6 | 306.9 → 370.9 |
| mac | 97 | 576 | 2.932 → 1.407 | 2.08× | 3377.3 → 1136.6 | 629.4 → 712.1 |
| mac | 97 | 1088 | 0.342 → 0.546 | 0.63× | 1136.7 → 1136.6 | 1185.8 → 1185.8 |
| mac | 513 | 64 | 149.439 → 8.490 | 17.60× | 31818.4 → 1344.6 | 323.0 → 768.5 |
| mac | 513 | 256 | 39.696 → 3.484 | 11.39× | 21254.1 → 1344.6 | 516.5 → 855.7 |
| mac | 513 | 576 | 15.024 → 2.725 | 5.51× | 13892.5 → 1344.6 | 839.0 → 1359.6 |
| mac | 513 | 1088 | 0.380 → 0.562 | 0.68× | 1344.7 → 1344.6 | 1605.0 → 1605.0 |
| black | 97 | 64 | 4.774 → 0.986 | 4.84× | 6066.4 → 1136.6 | 113.4 → 193.0 |
| black | 97 | 256 | 1.568 → 0.391 | 4.01× | 4337.6 → 1136.6 | 306.9 → 370.9 |
| black | 97 | 576 | 0.885 → 0.261 | 3.39× | 3377.3 → 1136.6 | 629.4 → 712.1 |
| black | 97 | 1088 | 0.189 → 0.191 | 0.99× | 1136.7 → 1136.6 | 1185.8 → 1185.8 |
| black | 513 | 64 | 25.326 → 1.005 | 25.19× | 31818.4 → 1344.6 | 323.0 → 768.5 |
| black | 513 | 256 | 8.097 → 0.436 | 18.56× | 21254.1 → 1344.6 | 516.5 → 855.7 |
| black | 513 | 576 | 4.192 → 0.313 | 13.37× | 13892.5 → 1344.6 | 839.0 → 1359.6 |
| black | 513 | 1088 | 0.251 → 0.241 | 1.04× | 1344.7 → 1344.6 | 1605.0 → 1605.0 |
| vostro | 97 | 64 | 11.067 → 2.309 | 4.79× | 6066.4 → 1136.6 | 113.4 → 193.0 |
| vostro | 97 | 256 | 4.364 → 1.349 | 3.24× | 4337.6 → 1136.6 | 306.9 → 370.9 |
| vostro | 97 | 576 | 2.877 → 1.073 | 2.68× | 3313.3 → 1136.6 | 629.4 → 712.1 |
| vostro | 97 | 1088 | 1.064 → 0.945 | 1.13× | 1136.7 → 1136.6 | 1185.8 → 1185.8 |
| vostro | 513 | 64 | 63.014 → 3.714 | 16.97× | 31818.4 → 1344.6 | 323.0 → 768.5 |
| vostro | 513 | 256 | 28.959 → 2.615 | 11.07× | 21254.1 → 1344.6 | 516.5 → 855.7 |
| vostro | 513 | 576 | 14.357 → 2.713 | 5.29× | 13316.5 → 1344.6 | 839.0 → 1359.6 |
| vostro | 513 | 1088 | 2.469 → 2.456 | 1.00× | 1344.7 → 1344.6 | 1605.0 → 1605.0 |

## Scope and reproduction

Each machine uses its own sparse 1 TiB file. Seventeen 128 × 128 Float32
matrices occupy 1,114,112 populated bytes spread from the first block to
the last. The file's logical extent exceeds physical RAM and VRAM. The
selected payload exceeds the smaller configured budgets only. This checks
wide offsets and bounded loading, without measuring a physical 1 TiB scan
or a working set larger than RAM. Reads can hit the OS page cache.
Host LRU retention is disabled. Weight and staging budgets are identical.
The workspace limit is 4 × rows × 264 bytes in addition to inputs, output
and weights. Whole-host RSS and driver reservations are outside these limits.

The first 17 IDs form a permutation. Every third subsequent row targets
the last block and the other rows repeat the permutation. Distinct features
test that repeated IDs preserve every original row. A scalar CPU reference
checks the entire ordered Float32 output exactly after every execution.
The interval includes selection, I/O, uploads, graph or Pascal product,
scatter and output download. It excludes file generation, input upload
and reference checks. Inputs are already resident in the layout each
policy needs. The new policy runs first in each case. No cross-machine
work or network I/O is inside the timing interval.

On M4 Pro use Metal. Build the Linux executable once on black and set BIN
to the executable path Cargo prints. Pin black to P-core CPU 8. Copy only
the executable to vostro for the MX250 Pascal run.

```sh
cargo test --locked --release -p tensor-engine --features metal --test device_weight_blocks -- partition_weights --ignored --nocapture --test-threads=1
cargo test --locked --release -p tensor-engine --features cuda --test device_weight_blocks --no-run
benchmarks/performance/on-black "$BIN" partition_weights --ignored --nocapture --test-threads=1
./blocks254 partition_weights --ignored --nocapture --test-threads=1
```

Use Python 3.10 or newer in this directory. Run
`python3 report.py mac.log black.log vostro.log` to import captured logs or
`python3 report.py` to regenerate the comparison from the saved trials.
