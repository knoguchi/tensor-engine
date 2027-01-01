# Granite prepared CUDA allocations

Granite uses its own [prepared Q8 session](../../../../tensor-engine-llm/src/prepared.rs),
which reserves KV, scratch, input and output buffers for both prompt and
decode shapes before inference. This control uses the existing #231
adaptive CUDA binary on black's RTX 4070 Ti SUPER, driver 595.112.13,
P-core 8. The CUDA path was unchanged by #232.

| Prompt | Saved #231 ms | Audit ms | Initial driver / runtime allocations | Subsequent allocations | TE peak bytes | NVML peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 174.364 | 174.338 | 264 / 3 | 0 | 1,454,564,312 | 1638 |
| 4096 | 347.758 | 347.036 | 264 / 3 | 0 | 2,113,204,440 | 2246 |

The [audit](audit.csv) counts CUDA allocation API calls in Nsight
Systems 2025.5.2. Both lengths made 264 `cuMemAllocAsync` and three
`cudaMalloc` calls before the first `cuLaunchKernel`. No further
allocations occurred. All 264 `cuMemFreeAsync` calls came after the
final prediction readback. Counts describe API calls. They cannot
establish how many physical pages the driver committed. Each trace
includes 774 readbacks and 772 graph launches.

The [unprofiled trials](granite.csv) and [saved #231 data](../../bindings/models/granite.csv)
use median prompt plus 128 decode steps over five warm sequences,
excluding the first sequence. All 1,548 predictions including cold
sequences matched the saved TE references. The independent NVML runs
also checked predictions and sampled process memory at approximately
1 ms intervals. Sampling can miss brief spikes. Neither TE nor NVML
peaks changed. No steady-state allocation was available to eliminate,
so these measurements serve as the unchanged control.

## Reproduce

Use the [same model and inputs](../../replay/granite/README.md), Linux
CUDA, Python 3.11 or newer and Nsight Systems. Run from the repository
root with a fresh destination.

```sh
cargo build --locked --release -p tensor-engine-llm --features cuda,qwen4 --example stress_granite
dir=benchmarks/stress/allocations/granite
python3 "$dir/run.py" target/granite-audit > target/granite-audit.csv
python3 "$dir/run.py" target/granite-audit --report-only
```

The script saves the Nsight reports, SQLite exports and timing CSV
under the destination directory. Only the timing CSV and audit summary
are checked in.
