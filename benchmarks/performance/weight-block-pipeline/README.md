# One-request lookahead for immutable weights

[Comparison](comparison.csv) · [Raw trials](trials.csv) · [Hardware test](../../../tensor-engine/tests/device_weight_blocks.rs)

The calling thread resolves the next resident IDs while the current bank is
valid. A single local reader stages misses while the caller runs the current
product and downloads its output. New weights overwrite the same bank only
after the consumer drains. A stream with only hits starts no reader.

## Latency

Median microseconds per request, 16 requests per trial. The saved column is
the [#252 device policy](../device-weight-blocks/medians.csv) on one primed
request. The serial control uses the same 16 requests as the pipeline in this
run. Use the paired control to judge the effect of lookahead. Negative deltas
mean lower latency.

| Host | Rows | Reuse | Saved | Serial | Pipeline | vs saved | vs serial | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mac | 32 | 100% | 358.0 | 307.3 | 322.5 | -9.92% | +4.93% | — |
| mac | 32 | 50% | 320.7 | 359.9 | 344.9 | +7.55% | -4.15% | 100.0% |
| mac | 32 | 0% | 358.2 | 310.8 | 304.1 | -15.10% | -2.15% | 100.0% |
| mac | 512 | 100% | 307.0 | 343.4 | 360.3 | +17.35% | +4.92% | — |
| mac | 512 | 50% | 311.4 | 293.1 | 287.8 | -7.58% | -1.81% | 100.0% |
| mac | 512 | 0% | 326.5 | 312.3 | 297.3 | -8.94% | -4.79% | 100.0% |
| mac | 2048 | 100% | 344.8 | 349.3 | 365.6 | +6.01% | +4.65% | — |
| mac | 2048 | 50% | 407.7 | 376.0 | 378.5 | -7.17% | +0.65% | 100.0% |
| mac | 2048 | 0% | 460.8 | 398.1 | 389.9 | -15.39% | -2.05% | 100.0% |
| black | 32 | 100% | 40.2 | 39.5 | 40.2 | +0.03% | +1.84% | — |
| black | 32 | 50% | 80.7 | 78.8 | 70.7 | -12.33% | -10.19% | 100.0% |
| black | 32 | 0% | 114.8 | 115.0 | 103.9 | -9.44% | -9.59% | 62.05% |
| black | 512 | 100% | 66.0 | 66.3 | 66.4 | +0.57% | +0.15% | — |
| black | 512 | 50% | 109.0 | 111.5 | 100.8 | -7.54% | -9.61% | 100.0% |
| black | 512 | 0% | 155.7 | 152.6 | 126.8 | -18.54% | -16.90% | 100.0% |
| black | 2048 | 100% | 156.7 | 141.6 | 142.3 | -9.18% | +0.53% | — |
| black | 2048 | 50% | 210.6 | 216.0 | 205.2 | -2.56% | -4.96% | 100.0% |
| black | 2048 | 0% | 256.1 | 264.5 | 234.4 | -8.47% | -11.38% | 100.0% |
| vostro | 32 | 100% | 90.7 | 90.7 | 92.6 | +2.15% | +2.09% | — |
| vostro | 32 | 50% | 284.9 | 274.1 | 273.0 | -4.18% | -0.39% | 72.74% |
| vostro | 32 | 0% | 456.9 | 453.8 | 454.3 | -0.58% | +0.10% | 28.46% |
| vostro | 512 | 100% | 567.5 | 575.2 | 524.6 | -7.55% | -8.79% | — |
| vostro | 512 | 50% | 993.5 | 914.9 | 890.2 | -10.40% | -2.70% | 100.0% |
| vostro | 512 | 0% | 1473.4 | 1388.2 | 1327.7 | -9.89% | -4.35% | 100.0% |
| vostro | 2048 | 100% | 1841.0 | 1732.4 | 1729.0 | -6.08% | -0.19% | — |
| vostro | 2048 | 50% | 2885.6 | 2903.0 | 2833.5 | -1.80% | -2.39% | 100.0% |
| vostro | 2048 | 0% | 4201.8 | 4164.6 | 4087.9 | -2.71% | -1.84% | 100.0% |

With misses, latency fell in 16 of 18 comparisons against serial. Black
benefited most, with 4.96–16.90% lower latency. Changes were smaller on
Metal and Pascal. On warm Metal, the pipeline took about 5% longer than
serial. Plain selection remains useful for stable working sets.

Overlap is the median fraction of background staging time inside the
preceding consumer interval, measured with the same monotonic host clock.
Staging includes host cache work, reads and staging copies for requests
2–16. The consumer includes graph setup where applicable, product, output
download and completion. A dash means there was no background staging.
100% means all measured staging fit inside that interval. This metric
cannot establish concurrent kernel and DMA activity. Input weight writes
remain ordered with respect to computations using the single bank.
The saved dataset contains no overlap timestamps. Its individual calls
have no inter-request prefetch by design.

## Traffic and memory

The report verifies every sample against the saved traffic and host peak.
Per request, add 512 output bytes per row to the transfer columns. Metal
uses unified memory, so these are logical payloads. The Pascal backend's
internal control flag is excluded as in the saved measurements.

| Reuse | File bytes | Weight upload bytes | Index bytes both directions | Host peak KiB |
| ---: | ---: | ---: | ---: | ---: |
| 100% | 0 | 0 | 40 | 512 |
| 50% | 262144 | 262144 | 72 | 768 |
| 0% | 524288 | 524288 | 104 | 1024 |

| Rows | Saved GPU bytes | Serial GPU bytes | Pipeline GPU bytes |
| ---: | ---: | ---: | ---: |
| 32 | 557316 | 557572 | 557700 |
| 512 | 1052676 | 1056772 | 1058820 |
| 2048 | 2637828 | 2654212 | 2662404 |

These peaks count live payloads. Both streams keep three ID inputs instead
of the saved test's single input. Lookahead adds one UInt32 rank per row
over serial. The GPU peak is the larger of lookup and product payloads.
The host peak counts the LRU and staging. Caller-owned output arrays,
metadata, driver overhead and OS page cache are excluded.

## Protocol

Each host creates its own file of 24 Float32 matrices of shape 128 × 128.
Use the same vectors, 8-slot bank, 512 KiB host LRU, 512 KiB staging limit
and resident UInt32 inputs as #252. Prime with the third selection and
cycle three selections. For 50% reuse keep blocks 4–7 and rotate the other
four between 0–3, 12–15 and 8–11. Two alternating sets would fit their
eight missing blocks in the host LRU and stop exercising file reads.
For zero reuse rotate three disjoint groups of eight. Check each output in
order against the CPU reference outside the timed interval. Include thread
startup and join, exclude priming and output array allocation. File reads
can hit the operating system page cache. Cold startup alone has no preceding
consumer and is excluded. Discard one warmup then alternate policy order
over seven trials per shape and state, for 378 samples and 6048 products.

Run the Metal test on M4 Pro. Build the Linux test on black, use the
executable path printed by Cargo as BIN and copy only that file to vostro.
The RTX 4070 Ti SUPER run uses two verified P-core CPUs for both policies.
The MX250 uses the direct Pascal product. No inter-host data exchange
takes place during a test.

```sh
cargo test --release --locked -p tensor-engine --features metal --test device_weight_blocks -- pipeline_weights --ignored --nocapture --test-threads=1
cargo test --release --locked -p tensor-engine --features cuda --test device_weight_blocks --no-run
taskset -c 8,10 "$BIN" pipeline_weights --ignored --nocapture --test-threads=1
./blocks253 pipeline_weights --ignored --nocapture --test-threads=1
```

From this directory use `python3 report.py mac.log black.log vostro.log`
to import captured output, or `python3 report.py` to check saved trials
and regenerate the comparison with Python 3.10 or newer.
