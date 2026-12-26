//! Decoding steps with a growing cache: the cache stays on the device, against
//! the cache passed through the host on every step. Untracked.

use std::time::Instant;

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType};

fn declared(dtype: DType) -> TensorType {
    TensorType {
        dtype,
        shape: ShapeConstraint::Unknown,
    }
}

fn graph(keep_state: bool) -> Graph {
    let mut b = GraphBuilder::new();
    let x = b.input(declared(DType::Float32), Cardinality::PerRow);
    let cache = b.input(declared(DType::Float32), Cardinality::PerRow);
    let w = b.input(declared(DType::Float32), Cardinality::Shared);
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

fn main() {
    let width: usize = std::env::args().nth(1).map_or(512, |s| s.parse().unwrap());
    let steps: usize = std::env::args().nth(2).map_or(512, |s| s.parse().unwrap());
    let w: Vec<f32> = (0..width * width)
        .map(|i| ((i * 7) % 13) as f32 * 0.01 - 0.06)
        .collect();
    let keys = [None, None, Some([9u8; 16])];
    let mut device = CachedDevice::new().unwrap();

    // Host cache: the whole cache goes in and comes out on every step.
    let reference = graph(false);
    let mut host_cache: Vec<f32> = Vec::new();
    let mut host_time = std::time::Duration::ZERO;
    for step in 0..steps {
        let x: Vec<f32> = (0..width)
            .map(|i| ((i + step) % 9) as f32 * 0.1 - 0.4)
            .collect();
        let t0 = Instant::now();
        let rows_cache = host_cache.len() / width;
        let inputs = [
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [1, width]),
                data: BufferView::from_slice(&x),
                rows: 1,
                is_constant: false,
            },
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [rows_cache, width]),
                data: BufferView::from_slice(&host_cache),
                rows: 1,
                is_constant: false,
            },
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [width, width]),
                data: BufferView::from_slice(&w),
                rows: 1,
                is_constant: true,
            },
        ];
        let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
        let resolved = reference.resolve(&types).unwrap();
        let d = resolved.output_descriptors().to_vec();
        let mut probs = vec![0.0f32; d[0].byte_size(1).unwrap() / 4];
        let mut grown = vec![0.0f32; d[1].byte_size(1).unwrap() / 4];
        let mut outputs = [
            TensorBatchOutput {
                descriptor: d[0].clone(),
                data: MutableBufferView::from_slice(&mut probs),
                rows: 1,
            },
            TensorBatchOutput {
                descriptor: d[1].clone(),
                data: MutableBufferView::from_slice(&mut grown),
                rows: 1,
            },
        ];
        device
            .execute(&resolved, &inputs, &keys, &mut outputs)
            .unwrap();
        drop(outputs);
        host_cache = grown;
        host_time += t0.elapsed();
    }

    // Session: the cache stays on the device.
    let stateful = graph(true);
    let session = 1u64;
    let mut session_time = std::time::Duration::ZERO;
    for step in 0..steps {
        let x: Vec<f32> = (0..width)
            .map(|i| ((i + step) % 9) as f32 * 0.1 - 0.4)
            .collect();
        let t0 = Instant::now();
        let cache_desc = device
            .state_descriptor(session, 1)
            .unwrap_or_else(|| TensorDescriptor::new(DType::Float32, [0, width]));
        let inputs = [
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [1, width]),
                data: BufferView::from_slice(&x),
                rows: 1,
                is_constant: false,
            },
            TensorBatch {
                descriptor: cache_desc,
                data: BufferView::from_slice::<f32>(&[]),
                rows: 1,
                is_constant: false,
            },
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [width, width]),
                data: BufferView::from_slice(&w),
                rows: 1,
                is_constant: true,
            },
        ];
        let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
        let resolved = stateful.resolve(&types).unwrap();
        let d = resolved.output_descriptors().to_vec();
        let mut probs = vec![0.0f32; d[0].byte_size(1).unwrap() / 4];
        let mut outputs = [TensorBatchOutput {
            descriptor: d[0].clone(),
            data: MutableBufferView::from_slice(&mut probs),
            rows: 1,
        }];
        device
            .execute_session(session, &resolved, &inputs, &keys, &mut outputs)
            .unwrap();
        drop(outputs);
        session_time += t0.elapsed();
    }
    println!(
        "width {width}, {steps} steps: host cache {:?} per step avg, session {:?} per step avg",
        host_time / steps as u32,
        session_time / steps as u32
    );
}
