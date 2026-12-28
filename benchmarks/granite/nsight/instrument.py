"""Add matching profiling ranges in a disposable checkout of both benchmark drivers."""
from pathlib import Path

root = Path.cwd()
rust = root / "tensor-engine-llm/examples/granite/main.rs"
cpp = root / "benchmarks/granite/llama.cpp"
if not (root / ".nsight-scratch").exists():
    raise SystemExit("use a disposable checkout marked .nsight-scratch")


def patch(path, changes):
    source = path.read_text()
    for target, replacement in changes:
        if source.count(target) != 1:
            raise ValueError(f"unexpected driver layout in {path}: {target}")
        source = source.replace(target, replacement)
    path.write_text(source)


patch(rust, [
    ("            samples.push(step(i == 0, batch)?);", """
            unsafe extern "C" {
                fn begin_step(step: usize);
                fn end_step();
            }
            if run != 0 { unsafe { begin_step(i); } }
            samples.push(step(i == 0, batch)?);
            if run != 0 { unsafe { end_step(); } }
"""),
])
patch(cpp, [
    ("int main(int argc", '''extern "C" void begin_step(size_t);
extern "C" void end_step();
int main(int argc'''),
    ("            const auto start = Clock::now();", """
            if (run) begin_step(pos ? pos - prompt + 1 : 0);
            const auto start = Clock::now();"""),
    ("            if (run) std::cout", "            if (run) end_step();\n            if (run) std::cout"),
])
