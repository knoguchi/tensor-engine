use std::io::{Read, Write};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, DeviceSession};
pub fn product<D: Device>(gpu: Option<&mut D>, a: &[f32], b: &[f32], k: usize) -> Vec<f32> {
    let n = b.len() / k;
    let desc = |shape| TensorDescriptor::new(DType::Float32, shape);
    let m = a.len() / k;
    let inputs = [
        TensorBatch {
            descriptor: desc([m, k]),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(a),
        },
        TensorBatch {
            descriptor: desc([k, n]),
            rows: 1,
            is_constant: true,
            data: BufferView::from_slice(b),
        },
    ];
    let ir: Graph = "(graph (per_row a Float32) (shared b Float32) (output (matmul a b)))"
        .parse()
        .unwrap();
    let graph = ir
        .resolve(&inputs.each_ref().map(|x| x.descriptor.clone()))
        .unwrap();
    let mut result = vec![f32::NAN; m * n];
    let mut out = [TensorBatchOutput {
        descriptor: desc([m, n]),
        rows: 1,
        data: MutableBufferView::from_slice(&mut result),
    }];
    if let Some(gpu) = gpu {
        let mut session = DeviceSession::new(gpu);
        let mut plan = session
            .prepare_backend(&graph, &inputs, 1, 1 << 20)
            .unwrap();
        plan.require_device().unwrap();
        plan.execute(&inputs, &mut out, true).unwrap();
        drop(plan);
        drop(session);
    } else {
        tensor_engine_runtime::execute(&graph, &inputs, &mut out).unwrap();
    }
    result
}
pub fn read(mut src: impl Read, count: usize) -> Vec<f32> {
    let mut bytes = vec![0; count * 4];
    src.read_exact(&mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}
pub fn write(mut dst: impl Write, v: &[f32]) {
    dst.write_all(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();
}
