# Checked neighbor reads in a pointwise expression

The [shared matcher](../../../tensor-engine-runtime/src/expression/stencil.rs)
folds single-use Float32 gathers with full-length UInt32 index maps into a
one-row expression on CUDA, HIP and Metal. Exposed gathers, partial reads
and multiple logical rows retain the original execution path.

The [test](../../../tensor-engine/tests/stencil_fusion.rs) evaluates
`-2*x[i] + (x[west[i]] + x[east[i]])` with a clamped left edge and a
periodic right edge. The baseline retains pointwise fusion and launches
two separate gathers. Both variants use the same resident inputs. All
output bits matched the scalar reference and each other.

## CUDA on black

RTX 4070 Ti SUPER, P-core CPU 8. [Raw measurements](black.csv) show the
median wall time through completion of eleven runs after a placement probe
and three warmups. Input upload and final result download are outside the
timer. A separate Nsight Systems trace verified three launches versus one
on every forward.

| Elements | Separate → fused µs | Time saved | Peak live allocation bytes |
| ---: | ---: | ---: | ---: |
| 4,096 | 16.073 → 12.016 | 25.24% | 98,304 → 65,536 |
| 221,184 | 29.566 → 19.243 | 34.92% | 5,308,416 → 3,538,944 |
| 1,048,576 | 83.577 → 49.757 | 40.47% | 25,165,824 → 16,777,216 |

The trace counts live stream allocations including three caller-owned
inputs, the result and any materialized gathers. It excludes pre-existing
device state and unused allocator capacity. The session's logical lifetime
counter in `peak_device_bytes` drops only four bytes because external
references can keep buffers allocated past their last graph use.

The initial kernel ran two dynamic loops over leaves and took 94.065 µs
at the largest size. Unrolling the bounded leaf loop and checking indices
as they are read eliminated the second traversal. Invalid indices set the
existing deferred device error before any out-of-bounds load.

## Reproduce

Run from the repository root on black with Nsight Systems on PATH.

```sh
cargo test --release --locked -p tensor-engine --features cuda --test stencil_fusion \
    -- --include-ignored --skip measure --test-threads=1 >cuda.log 2>&1
bin=$(sed -n 's/.*Running tests\/stencil_fusion.rs (\(.*\))/\1/p' cuda.log)
pin=benchmarks/performance/on-black
"$pin" "$bin" --ignored --exact measure --nocapture >timing.log
"$pin" nsys profile -t cuda --sample=none --cpuctxsw=none --cuda-memory-usage=true \
    --export=sqlite -o stencil "$bin" --ignored --exact measure --nocapture
python3 benchmarks/performance/stencil-fusion/report.py timing.log stencil.sqlite
```

Run `ci/pantheonsim.sh` for mi300x and rx6900xt with the ROCm SDK and
simulator libraries installed. The simulator checks placement, results,
invalid indices and reuse after errors at lengths 257 and 4,096. It
provides no AMD hardware performance measurements.
