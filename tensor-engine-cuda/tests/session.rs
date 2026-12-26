//! A cache that grows by one row per run and stays on the device, against a
//! CPU run that passes the whole cache every time. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType};

const WIDTH: usize = 4;
const STEPS: usize = 6;
const SESSION: u64 = 7;

fn declared(dtype: DType) -> TensorType {
    TensorType {
        dtype,
        shape: ShapeConstraint::Unknown,
    }
}

/// One step of attention over a cache: the new row is appended to the cache, and
/// the output is the softmax of the scores against every row. With `keep_state`,
/// the cache is kept as the state of the input instead of being an output.
fn graph(keep_state: bool) -> Graph {
    let mut b = GraphBuilder::new();
    let x = b.input(declared(DType::Float32), Cardinality::PerRow); // [1, WIDTH]
    let cache = b.input(declared(DType::Float32), Cardinality::PerRow); // [steps, WIDTH]
    let w = b.input(declared(DType::Float32), Cardinality::Shared); // [WIDTH, WIDTH]
    let new = b.matmul(x, w).unwrap();
    let grown = b.concat(cache, new, 0).unwrap();
    let t = b.transpose(grown, vec![1, 0]).unwrap();
    let scores = b.matmul(new, t).unwrap();
    let probs = b.softmax(scores).unwrap();
    if keep_state {
        b.state(cache, grown).unwrap();
        b.finish([probs]).unwrap()
    } else {
        b.finish([probs, grown]).unwrap()
    }
}

fn values(count: usize, offset: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i + offset) * 11) % 17) as f32 * 0.1 - 0.8)
        .collect()
}

fn batch<'a>(shape: &[usize], data: &'a [f32], rows: usize, is_constant: bool) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(data),
        rows,
        is_constant,
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn state_stays_on_the_device_and_matches_the_cpu() {
    let w = values(WIDTH * WIDTH, 3);
    let keys = [None, None, Some([5u8; 16])];
    let reference = graph(false);
    let stateful = graph(true);
    let mut device = CachedDevice::new().unwrap();
    let mut cpu_cache: Vec<f32> = Vec::new();

    for step in 0..STEPS {
        let x = values(WIDTH, step * 5);
        let rows = 1;
        let cpu_rows = cpu_cache.len() / WIDTH;

        // CPU: the whole cache goes in, and comes out.
        let cpu_inputs = [
            batch(&[1, WIDTH], &x, rows, false),
            batch(&[cpu_rows, WIDTH], &cpu_cache, rows, false),
            batch(&[WIDTH, WIDTH], &w, rows, true),
        ];
        let types: Vec<_> = cpu_inputs.iter().map(|b| b.descriptor.clone()).collect();
        let resolved = reference.resolve(&types).unwrap();
        let descriptors = resolved.output_descriptors().to_vec();
        let mut cpu_probs = vec![0.0f32; descriptors[0].byte_size(rows).unwrap() / 4];
        let mut cpu_grown = vec![0.0f32; descriptors[1].byte_size(rows).unwrap() / 4];
        let mut outputs = [
            TensorBatchOutput {
                descriptor: descriptors[0].clone(),
                data: MutableBufferView::from_slice(&mut cpu_probs),
                rows,
            },
            TensorBatchOutput {
                descriptor: descriptors[1].clone(),
                data: MutableBufferView::from_slice(&mut cpu_grown),
                rows,
            },
        ];
        tensor_engine_runtime::execute_with(&resolved, &cpu_inputs, &keys, &mut outputs, None)
            .unwrap();
        drop(outputs);
        cpu_cache = cpu_grown;

        // GPU: the cache is the session's state. The first call takes the empty
        // cache from the caller; later calls take the state, so the caller's cache is unused.
        let gpu_cache_desc = device
            .state_descriptor(SESSION, 1)
            .unwrap_or_else(|| TensorDescriptor::new(DType::Float32, [0, WIDTH]));
        let gpu_inputs = [
            batch(&[1, WIDTH], &x, rows, false),
            TensorBatch {
                descriptor: gpu_cache_desc.clone(),
                data: BufferView::from_slice::<f32>(&[]),
                rows,
                is_constant: false,
            },
            batch(&[WIDTH, WIDTH], &w, rows, true),
        ];
        let types: Vec<_> = gpu_inputs.iter().map(|b| b.descriptor.clone()).collect();
        let resolved = stateful.resolve(&types).unwrap();
        let descriptors = resolved.output_descriptors().to_vec();
        let mut gpu_probs = vec![0.0f32; descriptors[0].byte_size(rows).unwrap() / 4];
        let mut outputs = [TensorBatchOutput {
            descriptor: descriptors[0].clone(),
            data: MutableBufferView::from_slice(&mut gpu_probs),
            rows,
        }];
        device
            .execute_session(SESSION, &resolved, &gpu_inputs, &keys, &mut outputs)
            .unwrap();
        drop(outputs);

        for (i, (&c, &g)) in cpu_probs.iter().zip(&gpu_probs).enumerate() {
            assert!(
                (c - g).abs() <= 1e-5,
                "step {step} element {i}: cpu {c}, gpu {g}"
            );
        }
    }
    device.release_session(SESSION);
    assert!(device.state_descriptor(SESSION, 1).is_none());
}
