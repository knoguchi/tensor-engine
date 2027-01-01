"""Apply once to a disposable archive of the benchmark revision."""

from pathlib import Path

if Path(".git").exists():
    raise SystemExit("Use an unpacked git archive, not a checkout")


def inject(path, anchor, before="", after=""):
    p = Path(path)
    src = p.read_text()
    assert src.count(anchor) == 1, anchor
    p.write_text(src.replace(anchor, before + anchor + after))


with Path("tensor-engine-runtime/src/lib.rs").open("a") as f:
    f.write("""
pub struct Mark;
impl Mark {
    pub fn new(label: &str) -> Self {
        unsafe extern "C" { fn te_push(s:*const std::ffi::c_char); }
        let s = std::ffi::CString::new(label).unwrap();
        unsafe { te_push(s.as_ptr()); }
        Self
    }
}
impl Drop for Mark {
    fn drop(&mut self) {
        unsafe extern "C" { fn te_pop(); }
        unsafe { te_pop(); }
    }
}
""")
for phase, call in [
    ("prefill", "prefill_greedy(&input[..prompt])"),
    ("decode", "step_greedy(id)"),
]:
    inject(
        "tensor-engine-llm/examples/qwen4/main.rs",
        f"let next = model.{call}?;",
        f'let phase = tensor_engine_runtime::Mark::new("{phase}");',
        "drop(phase);",
    )

base = "tensor-engine-llm/src/qwen4/resident/"
inject(
    base + "graph.rs",
    "let graph = b.g.finish(outputs.to_vec())?;",
    "let _graph = tensor_engine_runtime::Mark::new(name);",
)
inject(
    "tensor-engine-runtime/src/device.rs",
    "let mut result = if let Some(&(_, state, shape)) = scan {",
    'let _op = crate::Mark::new(&format!("op:{}:{:?}", fused.map_or_else(|| tensor_engine_ir::operator_name(node), |f| f.name), op.output.shape));',
)
inject(
    "benchmarks/granite/llama.cpp",
    "const auto start = Clock::now();",
    'nvtxRangePushA(pos == 0 ? "prefill" : "decode");',
)
inject("benchmarks/granite/llama.cpp", "if (run) std::cout", "nvtxRangePop();")
