//! Graphs whose operations wait on the GPU, and reuse memory.
#![cfg(target_os = "macos")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};

/// Computes the outputs of `[size, size]` matrices x and y on both devices.
fn check(session: &mut DeviceSession<'_, Device>, outputs: &[String], size: usize, seed: usize) {
    let outputs = outputs.join(" ");
    let graph = format!("(graph (per_row x Float32) (per_row y Float32) (output {outputs}))");
    let graph: Graph = graph.parse().unwrap();
    let data: [Vec<f32>; 2] = std::array::from_fn(|i| {
        (0..size * size)
            .map(|j| ((j * 7919 + seed + i) % 1009) as f32 / 1009. / size as f32)
            .collect()
    });
    let descriptor = TensorDescriptor::new(DType::Float32, [size, size]);
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: descriptor.clone(),
        data: BufferView::from_slice(&data[i]),
        rows: 1,
        is_constant: false,
    });
    let resolved = graph
        .resolve(&[descriptor.clone(), descriptor.clone()])
        .unwrap();
    let count = resolved.output_descriptors().len();
    let mut results = [0, 1].map(|_| vec![vec![0f32; size * size]; count]);
    for (device, results) in results.iter_mut().enumerate() {
        let mut outputs: Vec<_> = results
            .iter_mut()
            .map(|data| TensorBatchOutput {
                descriptor: descriptor.clone(),
                data: MutableBufferView::from_slice(data),
                rows: 1,
            })
            .collect();
        if device == 0 {
            execute(&resolved, &inputs, &mut outputs).unwrap();
        } else {
            session
                .execute(&resolved, &inputs, &[], &mut outputs, 1 << 30)
                .unwrap();
        }
    }
    let [expected, actual] = &results;
    for (expected, actual) in expected.iter().zip(actual) {
        let largest = expected.iter().fold(0f32, |a, &b| a.max(b.abs()));
        for (i, (x, y)) in expected.iter().zip(actual).enumerate() {
            let is_close = (x - y).abs() <= 1e-4 * largest;
            assert!(is_close, "size {size}, seed {seed} at {i}: {x} {y}");
        }
    }
}

#[test]
fn queued_operations_match_the_cpu() {
    let mut device = Device::new().unwrap();
    let mut session = DeviceSession::new(&mut device);
    // Many operations that depend on each other, of both kinds of kernels.
    let mut chain = "x".to_string();
    for _ in 0..12 {
        chain = format!("(sqrt (add (matmul {chain} y) (mul (exp x) y)))");
    }
    let outputs = [
        chain.clone(),
        "(exp x)".to_string(),
        format!("(mul (exp x) {chain})"),
    ];
    for seed in 0..20 {
        // The sizes change, so that memory of other sizes is free.
        for size in [16, 17, 64, 70] {
            check(&mut session, &outputs[seed % 3..], size, seed);
        }
    }
}
