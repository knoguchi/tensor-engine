//! Exercise the same operator, cache, codec and graph contracts as CUDA.
extern crate tensor_engine_rocm as cudarc;
extern crate tensor_engine_rocm as tensor_engine_cuda;

#[path = "../shared/tests/codec.rs"]
mod codec;
#[path = "../shared/tests/graph_pipeline.rs"]
mod graph_pipeline;
#[path = "../shared/tests/matmul.rs"]
mod matmul;
#[path = "../shared/tests/on_device.rs"]
mod on_device;
#[path = "../shared/tests/operators.rs"]
mod operators;
#[path = "../shared/tests/runtime.rs"]
mod runtime;
#[path = "../shared/tests/selected.rs"]
mod selected;
#[path = "../shared/tests/types.rs"]
mod types;
