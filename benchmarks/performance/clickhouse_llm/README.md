# Granite inference in ClickHouse

The [saved run](../history/clickhouse-llm-io/metadata.json) uses the SQL
generation function behind `scripts/ask`. It records the state at #88, when
the function `tensorGraphEvaluate` was still called `tensor_run`. Both builds use the same ClickHouse
objects, model snapshot and memory counters from [#88](https://github.com/knoguchi/tensor-engine/pull/88).
The second adds [#87](https://github.com/knoguchi/tensor-engine/pull/87).
These are benchmark builds for this host-input workload. The integration
removes the old device-input staging charge where #87 replaces the copy.
It does not validate the accounting of the fallback device-buffer path.

## What changed

The non-loop branch of `ExecutableFunctionTensorRun::executeImpl` in
`src/Functions/tensor_run.cpp` builds host batches and calls
`te_model_execute`. The GPU still runs the graph. The direct buffer API
`te_model_execute_on_device` had **zero calls** in both builds.
All generated token ID hashes matched between builds.

CUPTI recorded **zero D2D bytes** in both builds at all six lengths, including
the four decode steps per trace. Kernel counts and explicit transfer sizes
matched for every step. Kernel loads, stores and copies implemented by kernels
are outside CUPTI memcpy counts.

| Prompt tokens | Prefill H2D MiB | Prefill D2H MiB | First decode H2D MiB | First decode D2H MiB |
|---:|---:|---:|---:|---:|
| 53 | 1354.925 | 4.969 | 4.973 | 5.063 |
| 128 | 1355.288 | 12.000 | 12.005 | 12.094 |
| 512 | 1357.820 | 48.000 | 48.006 | 48.094 |
| 1024 | 1362.945 | 96.000 | 96.008 | 96.094 |
| 2048 | 1379.195 | 192.000 | 192.012 | 192.094 |
| 4096 | 1435.695 | 384.000 | 384.020 | 384.094 |

The recursive SQL passes the KV cache as a host value. Its two planes,
24 layers, eight KV heads, 64 elements per head and four bytes per element
give 96 KiB per token. At 4096 tokens the first decode sends about 384 MiB
in each direction. Keeping KV state on the device across iterations and
reusing the loaded model across queries are separate optimization targets.

## Timing

| Tokens | Prefill before → after (tok/s) | Decode before → after (tok/s) | SQL before → after (ms) |
|---:|---:|---:|---:|
| 53 | 314.68 → 309.45 | 129.08 → 127.12 | 603 → 619 |
| 128 | 484.85 → 477.94 | 89.03 → 88.18 | 814 → 827 |
| 512 | 688.21 → 688.01 | 40.48 → 40.97 | 1818 → 1811 |
| 1024 | 719.46 → 719.72 | 23.47 → 23.1 | 3086 → 3120 |
| 2048 | 706.85 → 706.27 | 12.98 → 13.05 | 5719 → 5693 |
| 4096 | 648.73 → 647.58 | 6.87 → 6.73 | 11458 → 11961 |

Each server ran one warmup query, then all six lengths. Each measurement
generated 32 tokens. Prefill is the input length divided by the first model
call's time, including the initial transfer of weights. Decode is 31 divided
by the summed duration of the next 31 calls. The table reports medians of
three runs. A pilot and the first monitored pair were excluded because
another GPU workload overlapped much of the sweep. The retained order
was after/before, before/after, after/before. The GPU remained shared.
There was intermittent activity from another process, so small timing
differences cannot be attributed to #87. SQL time comes from `system.query_log` and includes preparation,
tokenization and recursive SQL. The query returns token IDs for validation.
Client startup and final text rendering are excluded.

## Memory for ClickHouse

Both builds retained **1,420,500,160 bytes (1.323 GiB)** of GPU constants
during generation. Read `TensorEngineGPUWeightBytes` while the model is
live. It can fall to zero on release. The query peaks
`TensorEnginePeakGPUBytes` and `TensorEnginePeakHostBytes` in
`system.query_log.ProfileEvents` matched the maximum of the corresponding
`te_last_call_memory()` values. The table covers a single query at a time.

| Tokens | Peak GPU prefill MiB | Peak GPU decode MiB | Peak host MiB | GPU weights + larger peak MiB |
|---:|---:|---:|---:|---:|
| 53 | 9.94 | 15.75 | 0.26 | 1370.44 |
| 128 | 24.00 | 29.81 | 0.63 | 1384.51 |
| 512 | 96.00 | 101.81 | 2.53 | 1456.51 |
| 1024 | 234.00 | 197.81 | 5.06 | 1588.69 |
| 2048 | 732.00 | 389.81 | 10.12 | 2086.69 |
| 4096 | 2520.00 | 773.81 | 20.25 | 3874.69 |

For sizing, add the concurrent constants once to the peak GPU working
memory. At 4096 input tokens this gives about **3.78 GiB** of accounted
device storage. The two counters have different lifetimes, so the sum is
an estimate. It excludes caller buffers, ClickHouse storage, CUDA context,
allocator pools and driver overhead. Host working memory excludes shared
weights and CPU-packed matrices. These are logical Tensor Engine bytes.
Do not sum per-call peaks across decode steps.

## Reproduce

Run `python3 benchmarks/performance/clickhouse_llm/report.py` to validate
the stored token hashes and query peaks and export the comparison as CSV.

For a fresh run, use a separate empty directory with a private ClickHouse
configuration named `config.xml`, TCP port 29300 on localhost, private
storage and query logging. Enable GPU and Tensor Engine GPU execution.
Use an independent snapshot of the Granite models, graphs, vocab, merges,
tensors_granite_q8 and SQL functions from the fixed-array deployment.
Keep the production server and storage separate.

The relinker targets the Linux ClickHouse Ninja build described in the
metadata and needs LLVM 22 and CUDA 13. Set `B` to the existing absolute
ClickHouse build directory, `TE` to the Tensor Engine repository containing
the pinned commits and `bench` to this directory of scripts. Run from the
private work directory.

```sh
export B TE
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
bash "$bench/prepare.sh"
for v in before after; do
    python3 server.py "$v" --trace
    python3 traffic.py "$v" > "$v/traffic.csv"
done
python3 paired.py --rounds 3
python3 paired.py --select 0 1 2
python3 "$bench/report.py" .
```

The link probe wraps both C entry points and records their monotonic
timestamps. The trace uses a CUPTI activity collector because Nsight
Systems failed during server startup at ClickHouse's `getpwuid` trap.
The collector uses the same monotonic clock and matches GPU event midpoints
to synchronized calls. Profiling runs are separate from timing.

Monitor GPU contention with `nvidia-smi pmon -s um -o T` and keep whole
pairs. Use `--start 3 --rounds 1` to replace a contaminated pair and pass
the retained round indices to `--select`.
