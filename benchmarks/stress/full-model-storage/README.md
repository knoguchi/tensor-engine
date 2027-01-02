# Full-model storage streaming on black

The model is the locally available two-shard Qwen4-35B-A3B
UD-Q4_K_XL text checkpoint. Its 36,239,364,384 bytes (33.75 GiB)
exceed black's 32,862,568,448 bytes of usable RAM (30.61 GiB) and
the RTX 4070 Ti SUPER's 16,376 MiB of VRAM. The measurement runs all
40 text layers. The base tensor payload alone is 35,634,471,424 bytes
(33.19 GiB), excluding the optional speculative head. The separate
vision projector is outside this text inference case.

The indexer retains the original GGUF shards. It writes a separate
layout file for recurrent weights and normalization conventions that
differ between the two readers. At inference time, embedding and
n-gram lookups read their rows, expert routing reads the selected
matrix ranges, and vocabulary scoring streams output blocks.
Weights are decoded to Float32 on the host and the resident TE graphs
compute on CUDA. The host cache limits decoded weight retention
independently of the device working budget.

## Results

| Execution | Prefill tok/s | Decode tok/s | Logical prefill reads | Logical reads per decode | Peak RSS | Peak process VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA, 10 GiB working budget, 128 MiB host cache | 0.145 | 0.127 | 21.30 GiB | 5.66 GiB | 704 MiB | 12,798 MiB |
| CUDA, 12 GiB working budget, 512 MiB host cache | 0.155 | 0.138 | 21.30 GiB | 5.66 GiB | 1,245 MiB | 14,036 MiB |
| TE CPU, 128 MiB host cache | 0.142 | 0.129 | 21.46 GiB | 5.66 GiB | 356 MiB | 0 MiB |

All three configurations predicted token IDs `2105 2059 220`
at the measured positions. The independent CPU reference, the local
llama.cpp fork tandem.cpp at `b22c7816a`, produced
`2105 12150 220` at those positions. The first fixed decode position
differs. Exact numerical equivalence with the reference remains
unestablished. In the CUDA runs the graphs executed the same
selected expert paths. Expert ranges accounted for 3.68 GiB of
logical reads per run. Neither decoded host cache retained enough
weights to hit on this access sequence. The larger GPU budget reused
34.24 GiB of previously uploaded decoded weights and cut total
uploads from 67.96 GiB to 33.73 GiB. Logical storage reads stayed
at 32.61 GiB. Global page cache was warm in the timed CUDA runs
and the processes recorded 152 KiB and zero physical reads,
respectively. An initial CUDA pilot recorded 7.46 GiB of block
device inputs through Linux rusage.

The CUDA runs ended with 66,414,592 bytes of live resident tensors.
This is a short-context test of sequence state and expert selection.
It does not measure long-context KV capacity.

The cancellation probe sent its request 250 ms into the decode
step after a completed prefill. It returned at 252 ms after reading
206,683,416 bytes during the interrupted step and published no decode
prediction. Live resident sequence storage was zero after reset.
The probe dropped the model after cancellation. The model file handles
went from three to zero. Per-process NVML VRAM went from a peak of
10,942 MiB to 842 MiB in the last live sample and was released when the
process exited. The timing includes driver cleanup.

[Raw phase timings and memory samples](summary.csv) can be regenerated
with `report.py`. The full-size layout file is generated locally and
contains 4,048,983,832 bytes. It is kept alongside the index and
separate from the original checkpoint's storage size. Index preparation
peaked at approximately 1.03 GiB of process RSS.

## Reproduce

Build the Qwen4 example with CUDA, then index the two already-local
GGUF shards in order. Run each command on black against the same index.

```sh
cargo build --release --locked -p tensor-engine-llm --features qwen4,cuda --example qwen4
python3 tensor-engine-llm/examples/qwen4/index_gguf.py checkpoint "$shards1" "$shards2"

d=benchmarks/stress/full-model-storage
pin=benchmarks/performance/on-black
q=target/release/examples/qwen4
export TE_QWEN4_TRACE_STORAGE=1
python3 "$d/measure.py" gpu-10g checkpoint "$pin" "$q" checkpoint \
  "785 6807 315 9625 374 11" --ids --device cuda --cache-mib 128 --device-mib 10240 --bench 4 1
python3 "$d/measure.py" gpu-12g checkpoint "$pin" "$q" checkpoint \
  "785 6807 315 9625 374 11" --ids --device cuda --cache-mib 512 --device-mib 12288 --bench 4 1
python3 "$d/measure.py" cancel checkpoint "$pin" "$q" checkpoint \
  "785 6807" --ids --device cuda --cache-mib 128 --device-mib 10240 --cancel-after-ms 250
python3 "$d/measure.py" cpu-control checkpoint "$pin" "$q" checkpoint \
  "785 6807 315 9625 374 11" --ids --device cpu --cache-mib 128 --bench 4 1
```

For the independent predictions, link
[compare.cpp](../../../tensor-engine-llm/examples/qwen4/compare.cpp)
with the compatible tandem.cpp library. Pass the first GGUF shard,
`-` in place of TE logits, and the same six IDs. The executable emits
the reference's top token at each input position.

Each speed run has four fixed prompt tokens and two fixed decode inputs.
Prefill throughput includes vocabulary scoring for the prompt's last
token. Decode throughput is calculated from the median of two token
times. The CUDA timings are short validation runs on P-core 8 and the
larger budget follows the smaller one. Compare the budgets with that
sampling and page-cache state in mind.

Logical reads count bytes returned to the program from its weight files,
regardless of page-cache hits. Physical reads come from Linux process
I/O accounting. NVML memory is per process and includes CUDA context
and allocator overhead. The runtime's pool high-water mark is recorded
separately in the logs. The post-cancellation samples count only open
handles to the two original shards and the layout file.
