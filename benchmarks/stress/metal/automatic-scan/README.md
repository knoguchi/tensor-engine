# Automatic rank-one scan on M4 Pro

Qwen4 Wide is a synthetic two-layer fixture. Its graph builder is unchanged.
The Metal resident pipeline recognizes the unrolled updates and emits the
final state and ordered projections in one dispatch per chunk. CUDA continues
to execute the original graph.

| Prompt | Phase | [Saved Metal](../a8c4b42/timings.csv) tok/s | [Automatic](timings.csv) tok/s | Change |
| ---: | --- | ---: | ---: | ---: |
| 32 | Prefill | 4,316.7 | 5,827.4 | +35.00% |
| 32 | Decode | 450.8 | 474.6 | +5.29% |
| 128 | Prefill | 5,568.1 | 8,197.2 | +47.22% |
| 128 | Decode | 439.1 | 458.4 | +4.38% |

The [shared protocol](../../README.md) uses one cold run and five warm
[trials](trials.csv) per prompt, with 16 fixed decode inputs. All 34
[predictions](predictions.csv) matched saved Metal and CPU. This checks
greedy IDs, not bitwise logits. The [graph tests](../../../../tensor-engine-metal/tests/automatic_scan.rs)
compare the full state and projections to the CPU with absolute error below
2e-6 on small fixtures. [Device counters](counters.csv) were unchanged.

A separate three-run [trace](profile.csv) includes the cold run. With
128 tokens, each run issued three 32-step scans and a 31-step scan, then
one single-step scan for the last prompt token and 16 for decode. With
32 tokens it issued one 31-step scan and the same 17 single steps.
[Dispatch counts](scans.csv) come from the rank_one_scan lines in the
trace logs. GPU command counts across three runs went from 4,314 to
3,786 at 128 and 3,243 to 3,075 at 32. These count command buffers,
which can contain multiple kernels. Wait counts and transfer bytes
did not change. The timing comparison uses separate untraced runs.

```sh
cargo build --release --locked -p tensor-engine-llm --features metal,qwen4 --example qwen4
python3 benchmarks/stress/run.py qwen metal --wide "$wide"
python3 benchmarks/stress/run.py qwen metal --wide "$wide" --trace
grep -h '^rank_one_scan,' target/stress/mac-metal-qwen-128-trace.log | sort | uniq -c
```
