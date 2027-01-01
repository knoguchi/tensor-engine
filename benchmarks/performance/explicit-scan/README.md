# Explicit ordered rank-one scan

[The driver](../../../tensor-engine/tests/explicit_scan.rs) compares
T chained calls of length one against one call of length T. Both use the
same kernel as automatic graph recognition. This measures batching a
recurrence through the explicit API. It does not establish a speedup
over a graph already recognized as a scan.

## CUDA on black

RTX 4070 Ti SUPER, P-core CPU 8. Eight independent 128 × 128 Float32
states. [Full results](black.csv) report median wall time through one
completion wait per sequence after three warmups and eleven timed runs.
Inputs are resident before timing. Both variants retain every projection
and the initial state. Downloads and CPU checks follow the last run.

| Steps | Chained → scan µs | Speedup | Launches | Peak live bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11.954 → 11.878 | 1.01× | 1 → 1 | 1,065,024 → 1,065,024 |
| 8 | 70.563 → 14.945 | 4.72× | 8 → 1 | 1,704,448 → 1,180,160 |
| 32 | 271.721 → 25.088 | 10.83× | 32 → 1 | 2,099,200 → 1,574,912 |
| 128 | 1,106.208 → 67.318 | 16.43× | 128 → 1 | 3,678,208 → 3,153,920 |

A separate Nsight Systems trace verified 2,422 launches across both
variants and all warmups and trials. The peak counts simultaneous live
stream allocations including inputs and results. It excludes device
initialization and unused allocator capacity. The chained variant needs
an extra 512 KiB to keep the previous state alive while writing the next
one. The scan keeps intermediate state in registers. The single-step
control runs identical code in both variants.

The final state and every ordered projection agreed bit for bit between
variants. The maximum absolute difference against the scalar Float32
recurrence was 1.05e-7 or less. Tests also check non-warp-aligned shapes,
overflow, incorrect buffer sizes, foreign streams and unchanged inputs.

## Reproduce

Run from the repository root on black with Nsight Systems on PATH.

```sh
cargo test --release --locked -p tensor-engine --features cuda --test explicit_scan \
    -- --ignored --skip measure --test-threads=1 >cuda.log 2>&1
bin=$(sed -n 's/.*Running tests\/explicit_scan.rs (\(.*\))/\1/p' cuda.log)
pin=benchmarks/performance/on-black
"$pin" "$bin" --ignored --exact measure --nocapture >timing.log
"$pin" nsys profile -t cuda --sample=none --cpuctxsw=none --cuda-memory-usage=true \
    --export=sqlite -o explicit "$bin" --ignored --exact measure --nocapture
python3 benchmarks/performance/fusion_report.py timing.log explicit.sqlite
```

The HIP checks in `ci/pantheonsim.sh` use the mi300x and rx6900xt
profiles. They exercise correctness and error handling only.
