//! Run the same graph and transfer assertions on both hardware backends.
#![cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Cardinality, Graph, GraphBuilder, Node, ShapeConstraint, TensorType,
    UnaryOp::{Exp, Reciprocal, Sqrt},
    ValueId,
};
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{Device, DeviceOp, execute, execute_on};

struct Trace {
    gpu: Gpu,
    uploads: usize,
    downloads: usize,
    kernels: Vec<ValueId>,
}

impl Device for Trace {
    type Buffer = <Gpu as Device>::Buffer;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        // Not every device has a kernel for it.
        if matches!(op.node, Node::ReduceSum { .. }) {
            return None;
        }
        self.gpu.workspace(op)
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        self.uploads += 1;
        Device::upload(&mut self.gpu, data)
    }

    fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
        self.downloads += 1;
        self.gpu.download(buffer, data)
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.kernels.push(op.id);
        self.gpu.compute(op, inputs)
    }
}

fn input(g: &mut GraphBuilder, cardinality: Cardinality) -> ValueId {
    g.input(
        TensorType {
            dtype: DType::Float32,
            shape: ShapeConstraint::Unknown,
        },
        cardinality,
    )
}

fn batch<'a>(shape: &[usize], data: &'a [f32], shared: bool) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(data),
        rows: 3,
        is_constant: shared,
    }
}

fn compare(graph: &Graph, inputs: &[TensorBatch<'_>], budget: usize) -> Trace {
    let types: Vec<_> = inputs.iter().map(|i| i.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let mut trace = Trace {
        gpu: Gpu::new().unwrap(),
        uploads: 0,
        downloads: 0,
        kernels: vec![],
    };
    let mut run = |gpu: bool| {
        let descriptor = resolved.output_descriptors()[0].clone();
        let rows = inputs[0].rows;
        let mut data = vec![f32::NAN; descriptor.byte_size(rows).unwrap() / 4];
        let mut outputs = [TensorBatchOutput {
            descriptor,
            rows,
            data: MutableBufferView::from_slice(&mut data),
        }];
        if gpu {
            execute_on(&resolved, inputs, &mut outputs, &mut trace, budget).unwrap();
        } else {
            execute(&resolved, inputs, &mut outputs).unwrap();
        }
        data
    };
    let expected = run(false);
    let actual = run(true);
    for (cpu, gpu) in expected.into_iter().zip(actual) {
        assert!(
            (cpu - gpu).abs() <= 1e-5 * cpu.abs().max(1.),
            "CPU {cpu} GPU {gpu}"
        );
    }
    trace
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn one_download_for_a_complete_graph() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let w = input(&mut g, Cardinality::Shared);
    let bias = input(&mut g, Cardinality::PerRow);
    let y = g.matmul(x, w).unwrap();
    let z = g.binary(Add, y, bias).unwrap();
    let half = g.scalar(DType::Float32, 0.5).unwrap();
    let scaled = g.binary(Mul, half, z).unwrap();
    let exp = g.unary(Exp, scaled).unwrap();
    let root = g.unary(Sqrt, exp).unwrap();
    let inv = g.unary(Reciprocal, root).unwrap();
    let graph = g.finish([inv]).unwrap();
    let inputs = [
        batch(
            &[2, 2],
            &[1., 2., 3., 4., 0., 1., -1., 2., 3., 1., 2., -1.],
            false,
        ),
        batch(&[2, 3], &[1., -1., 0., 0., 1., 2.], true),
        batch(&[3], &[0., 1., 2., 3., 1., -1., -1., 2., -2.], false),
    ];
    let trace = compare(&graph, &inputs, 1024);
    assert_eq!(trace.kernels, [y, z, half, scaled, exp, root, inv]);
    assert_eq!((trace.uploads, trace.downloads), (3, 1));
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn cpu_reduction_between_device_steps() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Mul, x, x).unwrap();
    let sum = g.reduce_sum(a, 0).unwrap();
    let norm = g.unary(Sqrt, sum).unwrap();
    let graph = g.finish([norm]).unwrap();
    let trace = compare(
        &graph,
        &[batch(&[2], &[3., 4., 5., 12., 8., 15.], false)],
        64,
    );
    assert_eq!(trace.kernels, [a, norm]);
    assert_eq!((trace.uploads, trace.downloads), (2, 2));
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn budget_and_shared_vector_product() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let w = input(&mut g, Cardinality::Shared);
    let y = g.matmul(x, w).unwrap();
    let z = g.binary(Add, y, y).unwrap();
    let graph = g.finish([z]).unwrap();
    let inputs = [
        batch(&[2], &[1., 2.], true),
        batch(&[2, 1], &[2., 3.], true),
    ];
    let trace = compare(&graph, &inputs, 28);
    assert_eq!(trace.kernels, [y, z]);
    assert_eq!((trace.uploads, trace.downloads), (2, 1));
    let trace = compare(&graph, &inputs, 24);
    assert_eq!(trace.kernels, [z]);
    assert_eq!((trace.uploads, trace.downloads), (1, 1));
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn spill_and_restore_a_live_branch() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let y = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let b = g.binary(Add, y, y).unwrap();
    let c = g.binary(Mul, b, b).unwrap();
    let d = g.binary(Mul, a, a).unwrap();
    let sum = g.binary(Add, c, d).unwrap();
    let graph = g.finish([sum]).unwrap();
    let inputs = [
        batch(&[1], &[1., 2., 3.], false),
        batch(&[1], &[4., 5., 6.], false),
    ];
    let trace = compare(&graph, &inputs, 24);
    // Two slots force a to spill and return. The final sum needs three slots.
    assert_eq!(trace.kernels, [a, b, c, d]);
    assert_eq!((trace.uploads, trace.downloads), (3, 3));
    let trace = compare(&graph, &inputs, 36);
    assert_eq!(trace.kernels, [a, b, c, d, sum]);
    assert_eq!((trace.uploads, trace.downloads), (2, 1));
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn shared_matrix_stays_within_the_graph_budget() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let w = input(&mut g, Cardinality::Shared);
    let y = g.matmul(x, w).unwrap();
    let graph = g.finish([y]).unwrap();
    let mut trace = Trace {
        gpu: Gpu::new().unwrap(),
        uploads: 0,
        downloads: 0,
        kernels: vec![],
    };
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut trace);
    let x = batch(&[2], &[1., 2., 3., 4., 5., 6.], false);
    let w = batch(&[2, 1], &[1., 2.], true);
    let resolved = graph
        .resolve(&[x.descriptor.clone(), w.descriptor.clone()])
        .unwrap();
    // 24 input + 8 weight + 12 output bytes. One byte less forces CPU.
    for (budget, uploads, downloads) in [
        (44, 2, 1),
        (44, 3, 2),
        (43, 3, 2),
        (44, 4, 3),
        (0, 4, 3),
        (44, 6, 4),
    ] {
        let mut data = [0f32; 3];
        session
            .execute(
                &resolved,
                &[x.clone(), w.clone()],
                &[None, Some([1; 16])],
                &mut [TensorBatchOutput {
                    descriptor: resolved.output_descriptors()[0].clone(),
                    rows: 3,
                    data: MutableBufferView::from_slice(&mut data),
                }],
                budget,
            )
            .unwrap();
        assert_eq!(data, [5., 11., 17.]);
        assert_eq!(session.cached_bytes(), if budget == 0 { 0 } else { 8 });
        assert_eq!(session.device().uploads, uploads);
        assert_eq!(session.device().downloads, downloads);
    }
}
