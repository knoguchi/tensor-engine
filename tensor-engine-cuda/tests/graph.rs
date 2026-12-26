//! Whole graphs on the GPU, against the CPU runtime. Every operator of the IR
//! appears. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{
    BinaryOp, Cardinality, Dim, GraphBuilder, ShapeConstraint, TensorType, UnaryOp,
};

const ROWS: usize = 3;
const TOLERANCE: f32 = 1e-4;

/// Outputs of one run, by element type.
enum Buf {
    F(Vec<f32>),
    U(Vec<u32>),
}

fn alloc(desc: &TensorDescriptor, rows: usize) -> Buf {
    let n = desc.byte_size(rows).unwrap() / 4;
    match desc.dtype {
        DType::Float32 => Buf::F(vec![f32::NAN; n]),
        DType::UInt32 => Buf::U(vec![0; n]),
        other => panic!("test output of {other:?}"),
    }
}

fn declared(dtype: DType) -> TensorType {
    TensorType {
        dtype,
        shape: ShapeConstraint::Unknown,
    }
}

fn values(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 13) % 19) as f32 * scale - 0.7)
        .collect()
}

fn run_cpu(
    graph: &tensor_engine_ir::Graph,
    inputs: &[TensorBatch<'_>],
    keys: &[Option<[u8; 16]>],
) -> Vec<Buf> {
    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let mut bufs: Vec<Buf> = resolved
        .output_descriptors()
        .iter()
        .map(|d| alloc(d, ROWS))
        .collect();
    let descriptors = resolved.output_descriptors().to_vec();
    let mut outputs: Vec<TensorBatchOutput<'_>> = bufs
        .iter_mut()
        .zip(descriptors)
        .map(|(buf, descriptor)| TensorBatchOutput {
            descriptor,
            data: match buf {
                Buf::F(v) => MutableBufferView::from_slice(v),
                Buf::U(v) => MutableBufferView::from_slice(v),
            },
            rows: ROWS,
        })
        .collect();
    tensor_engine_runtime::execute_with(&resolved, inputs, keys, &mut outputs, None).unwrap();
    drop(outputs);
    bufs
}

fn run_gpu(
    device: &mut CachedDevice,
    graph: &tensor_engine_ir::Graph,
    inputs: &[TensorBatch<'_>],
    keys: &[Option<[u8; 16]>],
) -> Result<Vec<Buf>, TensorError> {
    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    let resolved = graph.resolve(&types)?;
    let mut bufs: Vec<Buf> = resolved
        .output_descriptors()
        .iter()
        .map(|d| alloc(d, ROWS))
        .collect();
    let descriptors = resolved.output_descriptors().to_vec();
    let mut outputs: Vec<TensorBatchOutput<'_>> = bufs
        .iter_mut()
        .zip(descriptors)
        .map(|(buf, descriptor)| TensorBatchOutput {
            descriptor,
            data: match buf {
                Buf::F(v) => MutableBufferView::from_slice(v),
                Buf::U(v) => MutableBufferView::from_slice(v),
            },
            rows: ROWS,
        })
        .collect();
    device.execute(&resolved, inputs, keys, &mut outputs)?;
    drop(outputs);
    Ok(bufs)
}

fn assert_same(cpu: &[Buf], gpu: &[Buf]) {
    assert_eq!(cpu.len(), gpu.len());
    for (index, (c, g)) in cpu.iter().zip(gpu).enumerate() {
        match (c, g) {
            (Buf::F(c), Buf::F(g)) => {
                assert_eq!(c.len(), g.len(), "output {index}");
                for (i, (&a, &b)) in c.iter().zip(g).enumerate() {
                    let bound = TOLERANCE * b.abs().max(1.0);
                    assert!(
                        (a - b).abs() <= bound,
                        "output {index} element {i}: cpu {a}, gpu {b}"
                    );
                }
            }
            (Buf::U(c), Buf::U(g)) => assert_eq!(c, g, "output {index}"),
            _ => panic!("output {index} has different types"),
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn every_operator_matches_the_cpu() {
    let mut b = GraphBuilder::new();
    let x = b.input(declared(DType::Float32), Cardinality::PerRow); // [4, 8] per row
    let w = b.input(declared(DType::Int8), Cardinality::Shared); // Int8 [8, 8]
    let scale = b.input(declared(DType::Float32), Cardinality::Shared); // Float32 [8]
    let idx = b.input(declared(DType::UInt32), Cardinality::PerRow); // UInt32 [2]
    let w3 = b.input(declared(DType::Float32), Cardinality::Shared); // Float32 [2, 8, 8]
    let sel = b.input(declared(DType::UInt32), Cardinality::Shared); // UInt32 [2]

    let a = b.matmul(x, w).unwrap();
    let half = b.scalar(DType::Float32, 0.5).unwrap();
    let a2 = b.binary(BinaryOp::Add, a, half).unwrap();
    let m = b.binary(BinaryOp::Mul, a2, scale).unwrap();
    let e = b.unary(UnaryOp::Exp, m).unwrap();
    let sm = b.softmax(e).unwrap();
    let rs = b.reduce_sum(sm, 1).unwrap();
    let rc = b.unary(UnaryOp::Reciprocal, rs).unwrap();
    let g = b.binary(BinaryOp::Mul, sm, rc).unwrap();
    let h = b.concat(g, a, 1).unwrap();
    let sl = b.slice(h, 1, 2, 5).unwrap();
    let tr = b.transpose(sl, vec![1, 0]).unwrap();
    let flat = b.reshape(tr, vec![Dim::Fixed(20)]).unwrap();
    let kv = b.top_k_values(a, 3).unwrap();
    let ki = b.top_k_indices(a, 3).unwrap();
    let ga = b.gather(a, idx, 0).unwrap();
    let dq = b.dequantize(w).unwrap();
    let selected = b.gather(w3, sel, 0).unwrap();
    let out3 = b.matmul(x, selected).unwrap();
    let graph = b.finish([m, sm, flat, kv, ki, ga, dq, out3]).unwrap();

    let x_data = values(ROWS * 4 * 8, 0.25);
    let w_data: Vec<i8> = (0..64).map(|i| ((i * 7) % 23) as i8 - 11).collect();
    let scale_data = values(8, 0.01);
    let idx_data: Vec<u32> = vec![3, 0, 1, 2, 0, 0];
    let w3_data = values(2 * 8 * 8, 0.125);
    let sel_data: Vec<u32> = vec![1, 0];
    let key = |n: u8| Some([n; 16]);
    let inputs = [
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [4, 8]),
            data: BufferView::from_slice(&x_data),
            rows: ROWS,
            is_constant: false,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Int8, [8, 8]),
            data: BufferView::from_slice(&w_data),
            rows: ROWS,
            is_constant: true,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [8]),
            data: BufferView::from_slice(&scale_data),
            rows: ROWS,
            is_constant: true,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::UInt32, [2]),
            data: BufferView::from_slice(&idx_data),
            rows: ROWS,
            is_constant: false,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [2, 8, 8]),
            data: BufferView::from_slice(&w3_data),
            rows: ROWS,
            is_constant: true,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::UInt32, [2]),
            data: BufferView::from_slice(&sel_data),
            rows: ROWS,
            is_constant: true,
        },
    ];
    let keys = [None, key(1), key(2), None, key(3), key(4)];

    let cpu = run_cpu(&graph, &inputs, &keys);
    let mut device = CachedDevice::new().unwrap();
    // The second call finds the constants on the device.
    for _ in 0..2 {
        let gpu = run_gpu(&mut device, &graph, &inputs, &keys).unwrap();
        assert_same(&cpu, &gpu);
    }
}
