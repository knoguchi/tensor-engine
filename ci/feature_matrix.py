"""Check the handbook against Device overrides. No GPU or Rust build required."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("CPU", "CUDA", "Metal", "ROCm")
SUPPORTED = {"HW", "Sim", "Code"}
# Each entry names all required hooks for one user-visible implementation.
HOOKS = {
    "Qwen4 device-resident prefill routing": "grouped_row_dispatches",
    "Resident index compaction for storage": "compact_indices",
    "Partition oversized selections": "selection_bytes pack_rows scatter_rows",
    "Immutable weight block cache": "lookup_blocks weight_bank write_blocks",
    "Automatic CUDA graph regions": "enable_automatic_replay region_replay_enabled stage_region flush_region discard_region forget_regions region_stats",
    "ResidentPipeline expression fusion": "resident_fusion",
    "Automatic rank-one scan": "supports_rank_one_scan enqueue_scan",
    "Contiguous slice views": "shares_resident_slice resident_slice",
    "Partial resident updates": "enqueue_update",
    "Deferred waits across graphs": "supports_resident_queue",
    "Prefix completion under pressure": "commit_prefix wait_prefix",
    "Bounded resident buffer pool": "set_resident_pool_limit resident_pool_stats",
    "Binary operation during upload": "supports_binary_upload enqueue_binary_upload",
    "Input prefetch": "prefetch_input",
    "Output prefetch": "prefetch",
    "Int8 dequantization inside MatMul": "converts_matrices",
    "Integer K panels": "supports_integer_panels integer_panel",
    "Device Float32 accumulation": "accumulate_matmul",
    "Device Float64 accumulation": "accumulate_matmul_f64",
    "Device quantized accumulation": "accumulate_quantized",
    "Double-buffered K transfers": "pipeline_contraction k_pinned_capacity",
    "Pipelined matrix tiles": "pipeline_matmul",
}
# Separate entry points outside the Device trait. These checks only flag
# source drift. They cannot promote a backend to Sim or HW.
SYMBOLS = {
    "Sparse CSR and COO products": ("sparse.rs", "pub fn sparse_matmul("),
    "Ordered resident graph repetition": ("graph.rs", "fn logical_bytes(&self)"),
    "Metal dispatch plan and binding reuse": (
        "bindings.rs",
        "pub fn with_persistent_bindings(",
    ),
    "Scatter and scatter-add": ("strided.rs", "Call::Scatter("),
    "Convolution": ("strided.rs", "Call::Conv2d("),
    "Float16 and BFloat16 storage": ("strided.rs", "Call::HalfMatMul"),
    "Cached BF16 matrix products": ("bf16.rs", "pub fn with_bf16_cache("),
    "Group rows by device-resident indices": ("lib.rs", "pub fn grouped_row_dispatches("),
    "Gathered matrix bank times column vectors": ("expression.rs", "Column("),
    "MatMul with bias and activation": ("expression.rs", "Kernel::Projection("),
    "UInt8 conversion inside MatMul": ("expression.rs", "Kernel::UInt8MatMul"),
    "Packed row concatenation": ("expression.rs", "pub struct PackRows"),
    "Flat gather and map fusion": ("expression.rs", "stencil::fold("),
    "Elementwise fusion across ReduceSum": ("expression.rs", "reduction_dispatches"),
    "Wide RMS normalization": ("expression.rs", "RmsNorm::select("),
    "Strided view consumers": ("expression.rs", "ViewMap::select("),
    "Transpose and MatMul fusion": (
        "expression.rs",
        "transpose_product(graph, id, rows)",
    ),
    "Explicit rank-one scan": ("scan.rs", "pub fn enqueue_rank_one_scan("),
    "Fixed-shape graph capture and replay": (
        "graph_pipeline.rs",
        "pub struct GraphPipeline",
    ),
    "Grouped Q8_0 × Q8_1 pipeline": (
        "grouped_graph.rs",
        "pub struct GroupedGraphCache",
    ),
}
# Mandatory operations, diagnostics and implementation details without
# a separate capability. Review new Device methods before adding them here.
OTHER = {
    "projection_dispatch_cost",
    "workspace",
    "selected_workspace",
    "last_kernel",
    "upload",
    "upload_panel",
    "enqueue_input",
    "download",
    "download_output",
    "compute",
    "enqueue",
    "finish",
}


def matrix(text):
    rows = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == "Feature":
            if cells[1:-1] != list(BACKENDS):
                raise ValueError(f"Unexpected backend order: {line}")
            continue
        if len(cells) == 2 or cells[0].startswith("---"):
            continue
        name = cells[0]
        if len(cells) != 6 or name in rows or not name or not cells[-1]:
            raise ValueError(f"Malformed or duplicate row: {line}")
        for status in cells[1:-1]:
            if status not in SUPPORTED | {"No", "N/A"}:
                raise ValueError(f"Unknown status in {line}")
        rows[name] = dict(zip(BACKENDS, cells[1:-1]))
    return rows


def methods(path, declaration, rocm=False):
    # Inspect only top-level methods in the rustfmt-formatted block. A cfg
    # inside a method controls its implementation, not its availability.
    body = (ROOT / path).read_text().split(declaration + " {", 1)[1].split("\n}", 1)[0]
    names = set()
    enabled = True
    for line in body.splitlines():
        if line.startswith("    #[cfg("):
            conditional = line.strip()
            if conditional not in ("#[cfg(te_rocm)]", "#[cfg(not(te_rocm))]"):
                raise ValueError(f"Review conditional in {path}: {conditional}")
            enabled = enabled and (rocm == (conditional == "#[cfg(te_rocm)]"))
        match = re.match(r"    fn (\w+)\(", line)
        if match:
            if enabled:
                names.add(match[1])
            enabled = True
    return names


def check(rows):
    trait = methods("tensor-engine-runtime/src/device.rs", "pub trait Device")
    reviewed = OTHER.union(*(names.split() for names in HOOKS.values()))
    if trait != reviewed:
        raise ValueError(f"Review Device method changes: {sorted(trait ^ reviewed)}")
    for backend in BACKENDS[1:]:
        crate = "tensor-engine-" + backend.lower()
        source = ROOT / crate / ("shared" if backend == "ROCm" else "") / "src"
        path = source / "graph.rs"
        for name, (file, symbol) in SYMBOLS.items():
            if backend == "Metal" and file == "bf16.rs":
                file = "packed.rs"
            if backend == "Metal" and file == "strided.rs":
                file = "operators.rs"
            src = source / file
            found = src.is_file() and symbol in src.read_text()
            if name not in rows or found != (rows[name][backend] in SUPPORTED):
                raise ValueError(f"{backend}: review {symbol} and {name}")
        actual = methods(
            path, "impl tensor_engine_runtime::Device for Device", backend == "ROCm"
        )
        for name, hooks in HOOKS.items():
            provided = set(hooks.split()) & actual
            if provided and provided != set(hooks.split()):
                raise ValueError(f"{backend}: review partial hooks for {name}")
            if name not in rows or bool(provided) != (rows[name][backend] in SUPPORTED):
                raise ValueError(f"{backend}: update {name} in docs/feature-matrix.md")


if __name__ == "__main__":
    features = matrix((ROOT / "docs/feature-matrix.md").read_text())
    check(features)
    print(
        f"{len(features)} features, {len(HOOKS) + len(SYMBOLS)} source checks per GPU backend"
    )
