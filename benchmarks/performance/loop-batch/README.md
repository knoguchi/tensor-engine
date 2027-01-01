# Loop projection batching

The C API benchmark consumes a different Float32 row each step, projects
it through one K × N weight matrix and adds it to the previous sum.
It collects every prefix in order. One spare input row keeps the last
state nonempty. The baseline passes a no-op cancellation callback to
select the original step executor. The batch mode omits it. Both use the
same model text, initial values, weights and sampling policy.

| GPU | Steps | K × N | Step µs | Batch µs | Speedup | Peak KiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| M4 Pro Metal | 128 | 127 × 65 | 17418 | 491 | 35.45× | 191 → 129 |
| M4 Pro Metal | 128 | 256 × 512 | 17341 | 489 | 35.46× | 388 → 643 |
| M4 Pro Metal | 128 | 1024 × 1024 | 18902 | 555 | 34.08× | 1544 → 1544 |
| RTX 4070 Ti SUPER | 128 | 127 × 65 | 2736 | 1436 | 1.90× | 191 → 129 |
| RTX 4070 Ti SUPER | 128 | 256 × 512 | 2768 | 1512 | 1.83× | 388 → 643 |
| RTX 4070 Ti SUPER | 128 | 1024 × 1024 | 3257 | 1686 | 1.93× | 1544 → 1544 |

[Metal](metal.csv) and [CUDA](cuda.csv) include 4 and 32 steps too.
Time covers te_model_run through host collection, excluding model load,
tensor creation and the final host verification. The median uses calls
4–14. Each pair compares every collected value on the final call.
Maximum absolute differences were 0.00004387 and 0.00003577 respectively.
Peak is the maximum te_last_call_memory device_bytes across calls. This
measures logical call storage and excludes cached weights and driver pools.
Keeping all prefix results live can cost additional memory.

The first call of each fresh model is separate in the CSV. It includes
planning and backend startup and can be much slower. At four steps,
Metal 256 × 512 went from 1.09 to 153.13 ms and CUDA 127 × 65 from
0.24 to 37.71 ms. Each first call is one observation in a shared process
with the baseline first. These observations do not isolate startup causes.

Metal graph submissions fall from 128 to one at 128 steps. MPS product
encodes fall from 128 to one and TE dispatches stay at 128. MPS internal
kernel counts are unavailable. Nsight Systems counts 256 → 129 CUDA
kernels, including one product, one elementwise kernel and 127 strided
maps in the batch case. Both paths still read back 128 results.
This measures the general loop executor. Qwen4 uses its own Rust loop.

## Reproduce

Run from the repository root on the corresponding host.

```sh
report=benchmarks/performance/loop-batch/report.py
TE_METAL_TRACE=1 cargo test --locked --release -p tensor-engine --features metal --test model compare_loop_batch -- --ignored --nocapture >metal.log 2>&1
python3 "$report" metal.log >metal.csv

# On black, set bin to the test executable printed by cargo.
cargo test --locked --release -p tensor-engine --features cuda --test model --no-run
pin=benchmarks/performance/on-black
"$pin" "$bin" compare_loop_batch --ignored --nocapture >cuda.log
TE_LOOP_TRACE=1 "$pin" nsys profile -t cuda --export=sqlite -o trace "$bin" compare_loop_batch --ignored --nocapture
python3 "$report" cuda.log trace.sqlite >cuda.csv
```

Both CUDA runs use logical CPU 8. The single-call trace groups kernel
starts by the final download in each case and checks the number and size
of samples. The separate loop_batch_variants test covers changing limits,
repeated outputs, invariant products and sampled history on both GPUs.
