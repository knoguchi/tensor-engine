"""Instrument disposable copies only. Fail on source drift."""
from pathlib import Path
import sys

work = Path(sys.argv[1])
ggml = work / "ggml-1.3.0/src/ggml-metal"


def edit(file, before, after):
    text = file.read_text()
    if text.count(before) != 1:
        raise ValueError(f"unexpected source in {file}: {before}")
    file.write_text(text.replace(before, after))


# Keep ggml's node fusion. Start a new pass just before each encoded group.
ops = ggml / "ggml-metal-ops.cpp"
sig = "int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {"
edit(ops, sig, '''extern "C" void profile_pass(ggml_metal_encoder_t, const char *, const char *);
''' + sig + '''
    auto *t = ctx->node(idx);
    profile_pass(ctx->enc, ggml_op_name(t->op), t->name);''')
device = ggml / "ggml-metal-device.m"
edit(device, "struct ggml_metal_encoder {", """struct ggml_metal_encoder {
    id<MTLCommandBuffer> cmd;""")
edit(device, "    [res->obj retain];\n\n    return res;\n}\n\nvoid ggml_metal_encoder_free",
     """    res->cmd = cmd_buf;
    [res->obj retain];
    return res;
}

extern void *trace_encoder(void *, const char *, const char *);
void profile_pass(ggml_metal_encoder_t e, const char *op, const char *node) {
    [e->obj endEncoding];
    [e->obj release];
    e->obj = (id<MTLComputeCommandEncoder>)trace_encoder(e->cmd, op, node);
}

void ggml_metal_encoder_free""")
llama = work / "llama.cpp"
edit(llama, "int main(", '''extern "C" void trace_begin();
extern "C" void trace_end();
int main(''')
edit(llama, "if (metal) ggml_backend_load_all();", '''if (metal) ggml_backend_load_all_from_path(std::getenv("PROFILE_BACKENDS"));''')
edit(llama, "const auto start = Clock::now();", "trace_begin(); const auto start = Clock::now();")
edit(llama, "if (run) std::cout", "trace_end(); if (run) std::cout")

te = work / "te/tensor-engine-llm/src/metal.rs"
edit(te, "const PAGE: usize = 16;", """const PAGE: usize = 16;
unsafe extern "C" {
    fn trace_begin();
    fn trace_end();
    fn trace_encoder(buffer: *mut std::ffi::c_void, op: *const i8, node: *const i8)
        -> *mut ProtocolObject<dyn MTLComputeCommandEncoder>;
}""")
edit(te, '''        let enc = cmd
            .computeCommandEncoder()
            .ok_or_else(|| Error::other("no compute encoder"))?;''', '''        unsafe { trace_begin() };''')
edit(te, "            enc.setComputePipelineState", '''            let label = match name {
                "expert_glu" => "gate_up",
                "product" if params[3] == 1 => "gate_up",
                "product" | "tiled_mm" if params[3] == 2 => "down",
                "product" if params[1] == self.vocab => "output",
                "dense_qkv" | "dense_residual" | "product" | "tiled_mm" => "dense",
                _ => name,
            };
            let op = std::ffi::CString::new(name).unwrap();
            let node = std::ffi::CString::new(label).unwrap();
            // SAFETY: trace_encoder returns a retained encoder on this command buffer.
            let enc = unsafe { Retained::from_raw(trace_encoder(
                Retained::as_ptr(&cmd).cast_mut().cast(), op.as_ptr(), node.as_ptr())) }.unwrap();
            enc.setComputePipelineState''')
edit(te, "            launches += 1;", "            enc.endEncoding();\n            launches += 1;")
edit(te, "        enc.endEncoding();\n        cmd.commit();", "        cmd.commit();")
edit(te, "        Ok(launches)", "        unsafe { trace_end() };\n        Ok(launches)")
edit(device, "struct ggml_metal_pipeline {\n    id<MTLComputePipelineState> obj;",
     "struct ggml_metal_pipeline {\n    id<MTLComputePipelineState> obj;\n    char kernel[128];")
edit(device, "res.pipeline->obj = obj;", """res.pipeline->obj = obj;
        snprintf(res.pipeline->kernel, sizeof res.pipeline->kernel, "%s", base);""")
edit(device, "    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];",
     """    extern void trace_pipeline(const char *);
    trace_pipeline(pipeline.pipeline->kernel);
    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];""")
