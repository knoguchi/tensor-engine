# Resident Float32 RMS normalization

CUDA, Metal and HIP recognize the same last-axis graph
`(x * reciprocal(sqrt(reduce_sum(x*x) * scale + epsilon))) * weight`.
The [matcher](../../../tensor-engine-runtime/src/expression.rs) retains
both scalar constants. For widths above 256 the CUDA and HIP kernel
reduces one line per block, accumulates Float32 squares in Float64,
rounds to Float32 and applies the normalization and weight. A separate
output of the graph can still require materializing the reduction.

## CUDA on black

RTX 4070 Ti SUPER, P-core CPU 8. The baseline keeps expression fusion
enabled and disables only RMS fusion. [Measurements](black.csv) use a
shared weight vector and resident inputs. Times are medians of eleven
unprofiled executions through completion after one placement check and
three warmups. Initial upload and final download are excluded.

| Logical rows × lines × width | Separate → enabled µs | Time saved | Launches | Peak live bytes |
| --- | ---: | ---: | ---: | ---: |
| 1 × 1 × 1024 | 12.992 → 8.138 | 37.36% | 2 → 1 | 12,292 → 12,288 |
| 1 × 32 × 1024 | 14.428 → 8.124 | 43.69% | 2 → 1 | 266,368 → 266,240 |
| 1 × 128 × 1024 | 23.304 → 8.979 | 61.47% | 2 → 1 | 1,053,184 → 1,052,672 |
| 4 × 8 × 1025 | 15.501 → 8.331 | 46.26% | 2 → 1 | 266,628 → 266,500 |
| 1 × 8 × 4097 | 17.601 → 11.292 | 35.84% | 3 → 1 | 278,628 → 278,596 |

Both width-128 controls kept the same two kernels and peak bytes. The
CSV variant reports whether fusion was enabled. The fusion column shows
the selected implementation. Maximum absolute differences were zero
between CUDA paths and 4.77e-7 against the scalar Float64 reference
rounded to Float32. Explicitly rounding the scaled sum before adding
epsilon avoids contracting those operations into a single multiply-add.

A separate Nsight Systems run verified kernel names and live stream
allocations, including inputs and output, excluding pre-existing device
workspace and cached allocator capacity. Fusion saves one four-byte sum
per line. At width 4097 the baseline also launches a partial sum merge.

## Reproduce

From the repository root with Nsight Systems on PATH, run

```sh
cargo test --release --locked -p tensor-engine --features cuda --test rms_fusion \
    -- --ignored --skip measure --test-threads=1 >cuda.log 2>&1
bin=$(sed -n 's/.*Running tests\/rms_fusion.rs (\(.*\))/\1/p' cuda.log)
pin=benchmarks/performance/on-black
"$pin" "$bin" --ignored --exact measure --nocapture >timing.log
"$pin" nsys profile -t cuda --sample=none --cpuctxsw=none --cuda-memory-usage=true \
    --export=sqlite -o rms "$bin" --ignored --exact measure --nocapture
python3 benchmarks/performance/fusion_report.py timing.log rms.sqlite
```

The [tests](../../../tensor-engine/tests/rms_fusion.rs) exercise widths
255–257, shared and per-row weights, full and broadcast weights, exposed
sums, zeros, infinities and NaNs. Run the HIP tests with
`ci/pantheonsim.sh` for mi300x and rx6900xt. Simulation checks behavior
and dispatch only.
