# Concurrent Qwen4 weight-cache comparison

The experiment uses the real 40-layer Qwen4-35B-A3B UD-Q4_K_XL text
checkpoint from the [full-model storage benchmark](../../../stress/full-model-storage/README.md).
Two distinct checkpoint directories refer to the same immutable files.
They exercise separate cache namespaces with distinct inputs (token 785
and token 9625). Each serves two concurrent single-token prefill queries
on the RTX 4070 Ti SUPER on black. This validates competing deployments
of one checkpoint. The results describe short-context prefill.

Both policies receive 2 GiB total decoded-host capacity. The private
default gives each query worker 512 MiB. The shared policy uses one
2 GiB cache. Each worker has a separate 2 GiB CUDA working budget. The
workers are pinned to P-cores 0–15. The GPU and host caches remain
available to a worker across requests, and each request resets the
sequence. The timed sequence runs private, shared, shared, private,
with a fresh process and five synchronized request rounds per run.
This yields 20 queries per deployment per policy.

p95 uses the nearest-rank statistic over each deployment's requests.
Jain fairness compares the per-deployment service rates, defined as
completed requests divided by the sum of their measured latency.
The trace runs are separate from the latency measurements. For each
policy, four requests run with syscall tracing and no retained cache
from a prior process. The script unions byte intervals per backing
weight file. Repeat reads are the bytes returned by read syscalls
minus the union size, even when Linux supplies those bytes from its
page cache.

## Timed results

| Deployment | Private p95 | Shared p95 | Change | Predicted ID |
| --- | ---: | ---: | ---: | ---: |
| Input 785 | 21.416 s | 18.377 s | −14.2% | 4038 |
| Input 9625 | 21.416 s | 18.350 s | −14.3% | 65713 |

The two policies produced the same IDs on every request. Jain fairness
was 1.000000 to six decimal places for both policies. Across the 40
timed requests per policy, logical reads fell from 226.28 GiB to
113.42 GiB. The shared reservation peaked at 2 GiB and reached zero
when all sessions closed. See [timing summary](summary.csv) and raw
runs [1](1-private.csv), [2](2-shared.csv), [3](3-shared.csv), and
[4](4-private.csv).

## Rereads

The traced run touched the same 6.00 GiB of distinct file
ranges under both policies. The [reread summary](rereads.csv) shows
16.63 GiB of repeat reads for private caches and 5.33 GiB for
the shared cache, a 68.0% reduction. The [private](trace-private.csv)
and [shared](trace-shared.csv) request logs independently confirm the
total bytes counted from the trace.

## Reproduce

Use the local packed checkpoint and a second checkpoint directory
that refers to the same files. The original GGUF shard paths are
absolute in the manifest. The layout link satisfies its relative
path. The two directories give the cache separate namespaces.

```sh
d=benchmarks/performance/coordinated-caches/full-model
checkpoint=/path/to/packed-checkpoint
peer=/path/to/second-namespace
results=$(mktemp -d)
mkdir -p "$peer"
for f in config.json packed-checkpoint.json layout.bin; do
  ln -s "$checkpoint/$f" "$peer/$f"
done
cores=$(cat /sys/devices/cpu_core/cpus)
cargo build --release --locked -p tensor-engine-llm --features qwen4,cuda --example qwen4_cache
q=target/release/examples/qwen4_cache
run=0
for mode in private shared shared private; do
  run=$((run + 1))
  taskset --cpu-list "$cores" "$q" "$checkpoint" "$mode" 2048 \
    --peer "$peer" --cuda-mib 2048 --prefill-only --repeats 5 >"$results/$run-$mode.csv"
done
for mode in private shared; do
  strace -qq -ff -yy -s 0 -o "$results/trace-$mode" -e trace=read,lseek,pread64 \
    taskset --cpu-list "$cores" "$q" "$checkpoint" "$mode" 2048 \
    --peer "$peer" --cuda-mib 2048 --prefill-only >"$results/trace-$mode.csv"
done
python3 "$d/summarize.py" "$results"
python3 "$d/summarize.py" "$results" --trace "$checkpoint" "$peer"
```
