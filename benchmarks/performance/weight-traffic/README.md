# Planning immutable weight traffic

[All policies and payloads](medians.csv) · [Best fixed comparisons](comparison.csv) ·
[Calibration](calibration.csv) · [Raw samples](trials.csv) ·
[Hardware test](../../../tensor-engine/tests/device_weight_blocks.rs)

## Findings

Auto chose the policy with the lowest fixed median in 20 of 27 cases.
The median of the 27 relative latency differences was +0.24%. In 22
cases auto finished within 5% of the fastest fixed time or faster. These
figures include planning. They do not imply a guarantee on latency.

With four slots the planner selected two partitions. With eight or
sixteen slots it retained the primed bank at all three reuse levels.
A full read and regeneration were feasible in some cases but never
selected on these runs. Full replacement is the main weakness. On
vostro at 1024 KiB and no reuse, auto took 922.2 µs vs 840.3 µs for
selected ranges (+9.74%). The warm decision can avoid a second ID scan
after lookup, but a fixed selection can skip directory lookup altogether.
Elapsed time also includes device scheduling and output handling.

At 512 KiB and 100% reuse, auto read and uploaded zero weight bytes.
At 256 KiB, 100% reuse saved storage reads but still required 512 KiB
of weight uploads. The host LRU could hold the working set in both cases.
On a larger bank, retention can cost additional GPU space because it
keeps every reserved slot allocated.

## Median microseconds per request

Each fixed column forces a policy. A dash means the weight budget excludes
that policy. Each cell includes the final result download. The last column
compares auto with the fastest fixed median, including when the two paths
chose the same policy. Small negative deltas can arise from timing variation.

| Host | KiB | Reuse | Auto | Selected | Retain | Full | Regenerate | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mac | 256 | 0% | 1888.8 | 1892.1 | — | — | 1955.1 | -0.17% |
| mac | 256 | 50% | 1942.7 | 1944.0 | — | — | 2021.2 | -0.07% |
| mac | 256 | 100% | 1353.3 | 1404.9 | — | — | 1513.7 | -3.67% |
| mac | 512 | 0% | 458.2 | 422.7 | 471.8 | — | 532.8 | +8.41% |
| mac | 512 | 50% | 406.8 | 384.0 | 402.2 | — | 511.9 | +5.91% |
| mac | 512 | 100% | 370.7 | 384.8 | 371.0 | — | 535.2 | -0.08% |
| mac | 1024 | 0% | 476.1 | 517.5 | 507.8 | 482.5 | 610.4 | -1.33% |
| mac | 1024 | 50% | 351.9 | 395.4 | 348.5 | 371.9 | 481.3 | +0.97% |
| mac | 1024 | 100% | 292.3 | 366.8 | 313.7 | 361.8 | 468.6 | -6.80% |
| black | 256 | 0% | 202.3 | 202.5 | — | — | 315.2 | -0.07% |
| black | 256 | 50% | 193.7 | 192.1 | — | — | 309.7 | +0.84% |
| black | 256 | 100% | 184.9 | 184.7 | — | — | 312.5 | +0.09% |
| black | 512 | 0% | 137.3 | 137.6 | 140.6 | — | 246.2 | -0.20% |
| black | 512 | 50% | 96.1 | 125.3 | 95.9 | — | 244.9 | +0.24% |
| black | 512 | 100% | 54.9 | 118.1 | 51.7 | — | 244.2 | +6.23% |
| black | 1024 | 0% | 140.7 | 139.3 | 139.3 | 196.6 | 246.7 | +1.03% |
| black | 1024 | 50% | 96.0 | 125.3 | 95.3 | 196.6 | 244.8 | +0.71% |
| black | 1024 | 100% | 51.5 | 113.7 | 51.2 | 192.7 | 244.3 | +0.57% |
| vostro | 256 | 0% | 1006.6 | 1023.9 | — | — | 1313.2 | -1.68% |
| vostro | 256 | 50% | 978.9 | 985.4 | — | — | 1289.4 | -0.66% |
| vostro | 256 | 100% | 919.1 | 914.7 | — | — | 1268.2 | +0.48% |
| vostro | 512 | 0% | 939.7 | 857.8 | 930.5 | — | 1140.4 | +9.55% |
| vostro | 512 | 50% | 594.2 | 822.8 | 580.4 | — | 1112.7 | +2.38% |
| vostro | 512 | 100% | 317.6 | 814.9 | 315.1 | — | 1133.8 | +0.82% |
| vostro | 1024 | 0% | 922.2 | 840.3 | 924.8 | 1091.5 | 1118.8 | +9.74% |
| vostro | 1024 | 50% | 588.1 | 810.1 | 596.7 | 1086.0 | 1106.8 | -1.45% |
| vostro | 1024 | 100% | 307.1 | 789.5 | 315.1 | 1104.6 | 1116.8 | -2.53% |

## Data movement and peak payload

At 1024 KiB with 50% reuse all policies fit. The payload counts below
are the same across the three hosts. See the medians CSV for every budget
and reuse level. Byte counts exclude calibration and priming.

| Policy | File bytes | Upload bytes | Download bytes | Host peak bytes | Device peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auto / Retain | 262144 | 262208 | 131624 | 786432 | 1313804 |
| Selected | 262144 | 524288 | 131620 | 1048576 | 1182288 |
| Full | 1048576 | 1048576 | 131620 | 1572864 | 1312776 |
| Regenerate | 0 | 524288 | 131620 | 1048576 | 1182288 |

Transfers are logical weight, directory, ID metadata and output bytes.
Metal shares physical memory. The figures do not measure bus utilization.
Peak host payload covers the LRU and live staging, excluding caller-owned
arrays. GPU peak accounts for resident features, IDs, bank, output, rank
and partition workspace, and a four-byte product status allowance.
These are live tensor estimates, excluding pool slack, driver reservations,
allocator metadata, OS page cache and unrelated process memory.

## Protocol

Each machine executes locally. The benchmark uses 257 input rows
of 128 Float32 elements, with repeated IDs for eight of sixteen 128 × 128
matrices in a local file. Each block is 64 KiB. The weight and host
staging limits are both the listed budget. The separate host LRU holds
512 KiB and device workspace is capped at 1 MiB. Read bytes count the
source interface even when the filesystem serves cached data.

Reuse means the fraction of distinct IDs in common with a previous
request. Every trial primes the same state outside timing. Four slots
allow only host priming. Eight and sixteen slots prime both the host and
device. Results describe a single decision after priming, without
projecting cache effects onto subsequent requests. Each case rotates the
policy order, discards one warmup and records 21 trials. Forced retention
uses the existing direct selection API without planner overhead. Other
fixed paths use the public policy setting. Invalid fixed combinations must
return a budget error. The CPU reference checks every ordered output.

Each host calibrates separately with 15 samples after warmup. Read and
upload costs use one and eight blocks to separate startup and per-block
time. The other samples time resident lookup, ID compaction, another
product and CPU regeneration from the fixture formula. Regeneration
requires an explicit function that reproduces the immutable bytes.
The variable cost estimate excludes work already performed and the common
product. The direct retention reference does not estimate costs.

The [exhaustive runtime test](../../../tensor-engine-runtime/tests/weight_blocks.rs)
executes all feasible fixed alternatives for 5,376 cold-device cases.
It enumerates 56 distinct triples, eight host cache masks, four budgets
and three cost profiles. It prices observed ranges and operations and
checks the automatic cost against the minimum. All four policies win at
least once. This checks model decisions, independently of real latency.

## Reproduce

Run on M4 Pro, build the Linux test on black, and copy just that executable
to vostro. Use the path printed by Cargo for BIN. Black uses P-core CPU 8.

```sh
cargo test --release --locked -p tensor-engine --features metal --test device_weight_blocks -- weight_traffic --ignored --nocapture --test-threads=1
cargo test --release --locked -p tensor-engine --features cuda --test device_weight_blocks --no-run
benchmarks/performance/on-black "$BIN" weight_traffic --ignored --nocapture --test-threads=1
./blocks255 weight_traffic --ignored --nocapture --test-threads=1
```

Run `python3 report.py mac.log black.log vostro.log` in this directory
to import the captured logs, or `python3 report.py` to rebuild the two
summary files from saved samples with Python 3.10 or later.
