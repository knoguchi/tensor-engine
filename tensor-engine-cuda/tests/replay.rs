//! Pinned inputs, device outputs, and a captured step replayed with new
//! inputs, against the CPU. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType};

const ROWS: usize = 2;
const INNER: usize = 3;
const COLS: usize = 4;

fn graph() -> Graph {
    let mut b = GraphBuilder::new();
    let x = b.input(
        TensorType {
            dtype: DType::Float32,
            shape: ShapeConstraint::Fixed(vec![ROWS, INNER]),
        },
        Cardinality::Shared,
    );
    let w = b.input(
        TensorType {
            dtype: DType::Float32,
            shape: ShapeConstraint::Fixed(vec![INNER, COLS]),
        },
        Cardinality::Shared,
    );
    let y = b.matmul(x, w).unwrap();
    b.finish([y]).unwrap()
}

fn product(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; ROWS * COLS];
    for r in 0..ROWS {
        for c in 0..COLS {
            for k in 0..INNER {
                out[r * COLS + c] += x[r * INNER + k] * w[k * COLS + c];
            }
        }
    }
    out
}

fn constant<'a>(data: &'a [f32], shape: &[usize]) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(data),
        rows: 1,
        is_constant: true,
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn replayed_step_reads_the_new_pinned_inputs() {
    let graph = graph();
    let x0: Vec<f32> = (0..ROWS * INNER).map(|i| i as f32 - 2.0).collect();
    let x1: Vec<f32> = (0..ROWS * INNER).map(|i| 0.5 * i as f32 + 1.0).collect();
    let w: Vec<f32> = (0..INNER * COLS).map(|i| (i % 5) as f32 * 0.25).collect();
    let (kx, kw) = ([1u8; 16], [2u8; 16]);
    let keys = [Some(kx), Some(kw)];
    let mut device = CachedDevice::with_limit(0, 1 << 30).unwrap();

    let types: Vec<_> = [vec![ROWS, INNER], vec![INNER, COLS]]
        .iter()
        .map(|shape| TensorDescriptor::new(DType::Float32, shape.as_slice()))
        .collect();
    let resolved = graph.resolve(&types).unwrap();

    device.pin(kx, &constant(&x0, &[ROWS, INNER])).unwrap();
    device.pin(kw, &constant(&w, &[INNER, COLS])).unwrap();
    let inputs = [constant(&x0, &[ROWS, INNER]), constant(&w, &[INNER, COLS])];
    let eager = device.eager_step(&resolved, &inputs, &keys).unwrap();
    let mut got = vec![0.0f32; ROWS * COLS];
    let mut out = TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, &[ROWS, COLS]),
        data: MutableBufferView::from_slice(&mut got),
        rows: 1,
    };
    device.step_download(&eager, 0, &mut out).unwrap();
    device.check_step(&eager).unwrap();
    assert_eq!(got, product(&x0, &w), "eager step");

    // Captured once, then replayed after the pinned input changes.
    let captured = device.capture_step(&resolved, &inputs, &keys).unwrap();
    device.pin(kx, &constant(&x1, &[ROWS, INNER])).unwrap();
    device.replay_step(&captured).unwrap();
    let mut got = vec![0.0f32; ROWS * COLS];
    let mut out = TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, &[ROWS, COLS]),
        data: MutableBufferView::from_slice(&mut got),
        rows: 1,
    };
    device.step_download(&captured, 0, &mut out).unwrap();
    device.check_step(&captured).unwrap();
    assert_eq!(got, product(&x1, &w), "replayed step");
}
