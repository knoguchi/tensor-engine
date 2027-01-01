# Bounded resident buffer reuse

[CUDA results](black.csv) on black, RTX 4070 Ti SUPER, P-core CPU 8.
The [test](../../../tensor-engine/tests/resident_pool.rs) submits
`add(x,x)` on changing Float32 data. A cycle includes three host uploads,
graph submissions and completion waits. Graph parsing, result download
and verification are outside the timer. Every output element was checked.
Both paths use the same four-entry plan cache. Each round recorded 93
plan hits.

| Elements in a cycle | Budget | Cycle µs | New allocations | Reuses | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 × 4,096 | Disabled | 23.304 | 186 | 0 | 32,768 |
| 3 × 4,096 | 4 MiB | 20.186 | 0 | 186 | 32,768 |
| 3 × 4,096 | 1,728 KiB | 20.132 | 0 | 186 | 32,768 |
| 3 × 221,184 | Disabled | 234.007 | 186 | 0 | 1,769,472 |
| 3 × 221,184 | 4 MiB | 226.932 | 0 | 186 | 1,769,472 |
| 3 × 221,184 | 1,728 KiB | 227.070 | 0 | 186 | 1,769,472 |
| 4,096 → 24,576 → 221,184 | Disabled | 104.440 | 186 | 0 | 1,769,472 |
| 4,096 → 24,576 → 221,184 | 4 MiB | 98.735 | 0 | 186 | 1,998,848 |
| 4,096 → 24,576 → 221,184 | 1,728 KiB | 105.224 | 155 | 31 | 1,769,472 |

An unlimited logical budget disables TE retention on CUDA and HIP.
The finite limits cover checked-out and free graph buffers. At 4 MiB
all shapes stay available after warmup. Keeping the two smaller pairs
costs another 224 KiB. At 1,728 KiB the largest pair fills the pool,
so alternating sizes force repeated eviction and allocation. Its 0.75%
higher median time is small relative to the variation between runs.

Five runs each rotated the three policies across three rounds. Times
are medians of the 15 round medians. Each round had three warmup cycles
and 31 timed cycles. Run zero exhibited higher latency and remains in
the data. Counts are per timed round. Peak capacity includes warmup.
A separate Nsight Systems trace confirmed all 27 round counts and peaks
for one sweep, excluding fixed device state, driver caching and host
staging. A new allocation means a device allocation request, regardless
of whether the driver reused backing pages.

## Reproduce

Run from the repository root with Nsight Systems on PATH.

```sh
cargo test --release --locked -p tensor-engine --features cuda --test resident_pool \
    -- --ignored --skip measure --test-threads=1 >cuda.log 2>&1
bin=$(sed -n 's/.*Running tests\/resident_pool.rs (\(.*\))/\1/p' cuda.log)
pin=benchmarks/performance/on-black
for i in 0 1 2 3 4; do
    "$pin" "$bin" --ignored --exact measure --nocapture >"run$i.log"
done
"$pin" nsys profile -t cuda --sample=none --cpuctxsw=none --cuda-memory-usage=true \
    --export=sqlite -o pool "$bin" --ignored --exact measure --nocapture
python3 benchmarks/performance/resident-pool/report.py pool.sqlite run[0-4].log
```

PantheonSim runs the five correctness tests on mi300x and rx6900xt
through `ci/pantheonsim.sh`. They cover budget changes, retained views,
cancellation, abandoned readback, padding and exported results that
outlive their pipeline. Physical AMD performance remains unverified.
