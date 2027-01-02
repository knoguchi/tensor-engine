# Coordination of model weight reads

A shared host cache reserves one decoded value per immutable source
namespace and weight key. Independent Qwen4 sessions use the same
namespace when their checkpoint directories resolve to the same path.
The cache reserves space before starting a retained load. Other
queries can reuse the published value or wait for the in-flight load.
An interrupted or failed loader releases its reservation and lets
waiting queries retry. Published hits share a read lock. The cache
holds no lock during file I/O, decoding or waits for other readers.

Open model namespaces have equal byte entitlements, independent of
query count. An entitled miss can reclaim idle borrowed storage before
replacing its own oldest entry. Loads and values in active use stay
charged through their reservations. A request can read without
retention when it cannot reclaim sufficient space. The cap covers
reserved and retained host weights. Decode scratch, uncached values,
model state and GPU allocations have separate lifetimes.

## Competing working sets on black

The benchmark used P-cores 0–15 and read 128 KiB blocks from disjoint
windows of the #278 Qwen4 layout file. Each window represents a model's
weight address space. Each worker issues one synchronous query at a
time, with eight reads per query. The busiest model includes periodic
cold reads. The comparison splits the same total budget evenly across
private per-query LRU caches or shares it across registered models.
The file ranges are warmed in the OS page cache on both paths.

The sweep covers eight combinations of 1, 2 or 4 models and 1, 2, 4,
8 or 16 query workers, at 4, 8 and 16 MiB total budgets. Each worker
performs 24 warm queries and 96 measured queries per round. Four
paired rounds alternate policy order.

| Models / queries / budget | Reuse, private → shared | Reread MiB, private → shared | Worst model p95 ms, private → shared | Jain, private → shared |
| --- | ---: | ---: | ---: | ---: |
| 1 / 4 / 8 MiB | 0% → 100% | 378 → 0 | 0.076 → 0.0023 | 1.000 → 1.000 |
| 2 / 4 / 8 MiB | 0% → 93.75% | 375 → 21 | 0.082 → 0.056 | 0.989 → 0.528 |
| 4 / 16 / 8 MiB | 0% → 58.06% | 1,521 → 629.19 | 0.122 → 0.357 | 0.958 → 0.975 |
| 4 / 16 / 16 MiB | 0% → 100% | 1,521 → 0 | 0.170 → 0.0054 | 0.955 → 0.793 |

Reuse includes ordinary hits and queries that reuse another query's
load. Reread volume counts bytes read more than once during a
measurement round. [Summary data](summary.csv) also include all
logical file reads. Each round contributes the largest per-model
p95 and a Jain index over per-model service rates. Service rate is
completed queries divided by total time spent in those queries, so a
model with more workers receives no automatic weight in the index.
Tables report the median of the four rounds.

At 8 MiB with four models and 16 queries, the three quieter working
sets still miss entirely. Coalescing helps the model with 13 workers
and reduces total rereads. The worst p95 increases. The model-level
byte entitlement limits capacity interference. The [per-model data](model-summary.csv)
show different hit rates and service times under unequal working
sets and query counts. The [contention follow-up](pressure/README.md)
includes lock timing and the revised cache policy's results.

The [four-query CUDA comparison](full-model/README.md) measures the final
opt-in policy on the full Qwen4 model.

## Two queries on the Qwen4-35B-A3B checkpoint

A separate CPU run used the same packed checkpoint as #278 and a
2 GiB aggregate decoded-host budget. Two concurrent sessions each ran
one prompt token and one decode token. Both policies predicted IDs
`4038 13` for both sessions.

| Host policy | Logical file reads | Reused reads | Prefill, median of two | Decode, median of two |
| --- | ---: | ---: | ---: | ---: |
| Two private 1 GiB caches | 22.63 GiB | 0 of 6,348 | 18.573 s | 17.832 s |
| Shared 2 GiB cache | 11.31 GiB | 3,174 of 6,348 | 16.715 s | 16.857 s |

Of the reused reads, 2,919 joined an in-flight load. The shared cache's
peak reservation was 2,147,393,280 bytes. Its reservation returned to
zero after both sessions closed. The [two-query runs](qwen4.csv)
are an integration check. The contention sweep provides the latency
distribution comparisons.

## Reproduce

From the repository root on black, use the existing #278 packed
checkpoint and its layout file.

```sh
cores=$(cat /sys/devices/cpu_core/cpus)
checkpoint=/path/to/indexed-qwen4
cargo build --release --locked -p tensor-engine-runtime --example coordinated_cache
taskset --cpu-list "$cores" target/release/examples/coordinated_cache \
  "$checkpoint/layout.bin" > trials.csv
python3 benchmarks/performance/coordinated-caches/summarize.py trials.csv > summary.csv

cargo build --release --locked -p tensor-engine-llm --features qwen4 --example qwen4_cache
for policy in private shared; do
  taskset --cpu-list "$cores" target/release/examples/qwen4_cache "$checkpoint" "$policy" 2048
done
```
