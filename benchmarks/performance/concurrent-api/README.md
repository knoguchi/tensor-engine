# Concurrent GPU calls through the C ABI and ClickHouse

This baseline measures synchronous graph calls before integrating
`QueryQueue`. The benchmark-only [patch](trace.patch) records elapsed
time around `lock_device()` and execution until immediately before the
guard drops. It writes one record after unlocking. Normal library builds
are unchanged. The trace excludes other acquisitions such as model
release. Request and lock logs have independent ordering.

## Workload

Both clients use the [same graph](../clickhouse/measure.py). One request
processes 1,024 vectors of 512 Float32 elements through 32 products with
a shared 512 × 512 identity matrix. Each input row repeats its row number.
Every result must sum to 523,776 over the first output coordinate.
The runner checks one successful GPU execution of 1,024 rows per request.

- C uses a shared immutable model, shared input and independent reusable
  output per calling thread. Python ctypes releases the GIL around the
  [C wrapper](client.c). Timing includes the wrapper and checksum.
- ClickHouse uses a local persistent HTTP connection per client, one
  query thread, a Memory input table, MergeTree weights, FixedArray and
  `tensorGraphEvaluate`. Timing includes SQL processing and response
  readback. Query caching is disabled. The client and server share the
  same P-core set.

Each client warms up three times and then keeps one request outstanding
for 12 seconds plus drain. QPS uses elapsed wall time through the last
response. Latencies are nearest-rank percentiles. Wait share divides
total acquisition time by total client latency. Lock busy divides total
held time by wall time. Calls use GPU 0 on black's RTX 4070 Ti SUPER.
Logical CPUs 0–15 cover eight physical P-cores including their SMT siblings.

NVML reports device-wide kernel activity sampled about every 50 ms.
Discard the first second for utilization only. Samples can overlap the
same NVML reporting interval. Peak VRAM uses the benchmark process's
compute allocation including context and pools. Peak host memory uses
that process's resident set. For ClickHouse the separate HTTP load
generator is excluded. These are sampled high-water marks including
warm caches, so brief peaks can be missed. Processes persist across
levels within each sweep.

## Observed concurrency limit

TE alone reached 759 requests/s with one caller. ClickHouse peaked at
755 requests/s with eight callers. At 32 clients, graph lock wait accounted
for 96.8% of C latency and 93.8% of HTTP latency. Both paths spent over
99% of wall time inside the graph critical section at this level.
The lock protects execution including transfers and completion waits.
These measurements establish serialization. They cannot predict how
much parallel streams will help on a GPU already busy about 80% of the time.

| Path | Clients | QPS | Mean ms | p95 ms | Mean wait ms | Wait share % | GPU % | Peak VRAM MiB | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C ABI | 1 | 758.65 | 1.32 | 1.34 | 0.00 | 0.00 | 84.46 | 254.00 | 440.04 |
| C ABI | 2 | 743.47 | 2.69 | 2.77 | 1.33 | 49.32 | 82.50 | 254.00 | 444.60 |
| C ABI | 4 | 732.04 | 5.46 | 5.57 | 4.07 | 74.44 | 81.62 | 254.00 | 450.26 |
| C ABI | 8 | 722.90 | 11.06 | 11.29 | 9.65 | 87.20 | 80.50 | 254.00 | 458.81 |
| C ABI | 16 | 724.34 | 22.07 | 22.76 | 20.66 | 93.60 | 80.73 | 254.00 | 479.36 |
| C ABI | 32 | 716.51 | 44.58 | 46.53 | 43.15 | 96.79 | 79.53 | 254.00 | 516.74 |
| ClickHouse | 1 | 351.39 | 2.84 | 3.15 | 0.00 | 0.00 | 39.89 | 254.00 | 728.16 |
| ClickHouse | 2 | 704.38 | 2.84 | 2.99 | 0.15 | 5.18 | 79.40 | 254.00 | 733.01 |
| ClickHouse | 4 | 742.09 | 5.39 | 5.77 | 2.98 | 55.36 | 82.01 | 254.00 | 742.65 |
| ClickHouse | 8 | 755.00 | 10.59 | 11.36 | 8.30 | 78.34 | 82.91 | 254.00 | 760.15 |
| ClickHouse | 16 | 704.92 | 22.68 | 23.35 | 19.95 | 87.96 | 78.79 | 254.00 | 798.70 |
| ClickHouse | 32 | 697.44 | 45.80 | 46.80 | 42.97 | 93.83 | 78.27 | 254.00 | 875.65 |

[Full results](summary.csv) include p50, p99, p95 wait, lock duration and
request counts. Single-client waits below 0.01 ms round to zero above.
ClickHouse ran first and exited before the C sweep. This is one dense
graph on one host. It does not exercise generation, KV cache or streaming.
For the next scheduler comparison retain this workload and add a small
graph with spare GPU capacity. Check queue wait and starvation as well
as throughput. For example C at two clients had a 2.77 ms p95 but a
23.36 ms p99.

## Reproduce

Use a disposable archive of the measured TE revision (9f8453b) with
this benchmark directory added. The patch requires a writable trace
file. Use an ABI 3 ClickHouse GPU build matching black's fixed-array
checkout at 04c196b6f0ef, LLVM 22, CUDA and NVML. The older #80 binary
requires ABI 2. The private server binds loopback port 18180 and allows
passwordless local access, so use a trusted, isolated machine with the
port free. The script stops its own server after measurement.

```sh
set -eu
d=benchmarks/performance/concurrent-api
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
git apply "$d/trace.patch"
cargo build --release --locked -p tensor-engine --features cuda
lib=target/release/libtensor_engine.a
gcc -Wall -Werror -O3 -shared -fPIC -Itensor-engine/include -o client.so "$d/client.c" "$lib" -ldl -lm -lpthread
python3 benchmarks/performance/clickhouse/relink.py "$HOME/p/ClickHouse-fixed-array/build_gpu" "$lib"
bash "$d/server.sh" ch 12
export TE_LOCK_TRACE=$PWD/locks.csv
taskset -c 0-15 python3 -B "$d/run.py" c c 12
python3 -B "$d/summary.py" . >summary.csv
```
