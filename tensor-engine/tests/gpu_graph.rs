//! Run the same graph and transfer assertions on both hardware backends.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", any(feature = "cuda", feature = "rocm"))
))]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
#[cfg(all(target_os = "linux", not(feature = "rocm")))]
use tensor_engine_cuda::Device as Gpu;
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Cardinality, Graph, GraphBuilder, Node, ShapeConstraint, TensorType,
    UnaryOp::{Exp, Reciprocal, Sqrt},
    ValueId,
};
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
#[cfg(all(target_os = "linux", feature = "rocm"))]
use tensor_engine_rocm::Device as Gpu;
use tensor_engine_runtime::{Device, DeviceOp, execute, execute_on};

struct Trace {
    host_reduce: bool,
    gpu: Gpu,
    uploads: usize,
    downloads: usize,
    kernels: Vec<ValueId>,
}

impl Trace {
    fn new() -> Self {
        Self {
            gpu: Gpu::new().unwrap(),
            host_reduce: true,
            uploads: 0,
            downloads: 0,
            kernels: vec![],
        }
    }
}

impl Device for Trace {
    type Buffer = <Gpu as Device>::Buffer;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        // Not every device has a kernel for it.
        if self.host_reduce && matches!(op.node, Node::ReduceSum { .. }) {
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
        TensorType::new(DType::Float32, ShapeConstraint::Unknown),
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
    let mut trace = Trace::new();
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
    let mut trace = Trace::new();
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

/// Small panels force multiple K passes, including a short Int8 tail.
/// The declared weights are shared across rows, never expanded to f32.
#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn stream_quantized_products() {
    use tensor_engine_core::{Encoding, Q8Block};
    use tensor_engine_runtime::DeviceSession;
    let mut gpu = Gpu::new().unwrap();
    for (format, rows, k, n, budget) in [
        ("Q8_0", 3, 224, 13, 1536),
        ("Int8", 3, 229, 13, 1536),
        ("Int8", 9, 512, 64, 8192),
        ("Q8_0", 3, 64, 129, 4096),
        ("Int8", 2, 17, 129, 1024),
    ] {
        let graph: Graph =
            format!("(graph (per_row x Float32) (shared w {format}) (output (matmul x w)))")
                .parse()
                .unwrap();
        let x: Vec<_> = (0..rows * k)
            .map(|i| ((i * 17 % 43) as f32 - 21.) * (1 + i / 32 % 5) as f32 / 37.)
            .collect();
        let bytes: Vec<i8> = (0..k * n).map(|i| (i * 13 % 29) as i8 - 14).collect();
        let blocks: Vec<_> = bytes
            .as_chunks::<32>()
            .0
            .iter()
            .enumerate()
            .map(|(i, v)| Q8Block {
                scale: [0x3800u16, 0x3c00, 0x4000][i % 3].to_le_bytes(),
                values: *v,
            })
            .collect();
        let (w, data) = if format == "Q8_0" {
            (
                TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [k, n]),
                BufferView::from_slice(&blocks),
            )
        } else {
            (
                TensorDescriptor::new(DType::Int8, [k, n]),
                BufferView::from_slice(&bytes),
            )
        };
        let inputs = [
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [k]),
                data: BufferView::from_slice(&x),
                rows,
                is_constant: false,
            },
            TensorBatch {
                descriptor: w,
                data,
                rows,
                is_constant: true,
            },
        ];
        let g = graph
            .resolve(&inputs.each_ref().map(|i| i.descriptor.clone()))
            .unwrap();
        let mut expected = vec![0f32; rows * n];
        let mut actual = vec![f32::NAN; rows * n];
        let descriptor = &g.output_descriptors()[0];
        fn out<'a>(
            descriptor: &TensorDescriptor,
            rows: usize,
            data: &'a mut [f32],
        ) -> TensorBatchOutput<'a> {
            TensorBatchOutput {
                descriptor: descriptor.clone(),
                rows,
                data: MutableBufferView::from_slice(data),
            }
        }
        execute(&g, &inputs, &mut [out(descriptor, rows, &mut expected)]).unwrap();
        let mut session = DeviceSession::new(&mut gpu);
        session.set_k_tiling(true);
        session.set_k_pipeline(true);
        for streaming in [false, true] {
            actual.fill(f32::NAN);
            let mut outputs = [out(descriptor, rows, &mut actual)];
            let (up, down, peak) = if streaming {
                let stats = session
                    .execute_streaming(&g, &inputs, &[], &mut outputs, budget)
                    .unwrap();
                (
                    stats.uploaded_bytes,
                    stats.downloaded_bytes,
                    stats.peak_bytes,
                )
            } else {
                session
                    .execute(&g, &inputs, &[], &mut outputs, budget)
                    .unwrap();
                let s = session.resources();
                (s.uploaded_bytes, s.downloaded_bytes, s.peak_bytes)
            };
            assert!(peak > 0 && peak <= budget, "{format} {k} {peak}");
            let minimum = data.byte_len() + 4 * rows * k;
            assert!(up >= minimum);
            if k == 64 {
                // Full-depth Q8 column panels reuse the same activation.
                assert_eq!(up, minimum);
            }
            assert!(down >= 4 * rows * n);
            #[cfg(target_os = "linux")]
            assert_eq!(down, 4 * rows * n);
            for (&a, &b) in actual.iter().zip(&expected) {
                assert!(
                    (a - b).abs() <= 0.001 + 1e-5 * b.abs(),
                    "{format} {k} {a} vs {b}"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn inspect_actual_kernel_placement_and_transfers() {
    use tensor_engine_runtime::{DeviceSession, Fallback};
    let mut gpu = Gpu::new().unwrap();
    let mut session = DeviceSession::new(&mut gpu);
    session.set_profiling(true);
    let graph:Graph="(graph (per_row x Float64) (let* ((a (transpose x 1 0))) (output (transpose (abs a) 1 0))))".parse().unwrap();
    let ty = TensorDescriptor::new(DType::Float64, [2, 2]);
    let g = graph.resolve(std::slice::from_ref(&ty)).unwrap();
    let values = [1f64, -2., 3., 4.];
    let x = TensorBatch {
        descriptor: ty.clone(),
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(&values),
    };
    let mut y = [0f64; 4];
    let mut outputs = [TensorBatchOutput {
        descriptor: ty.clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut y),
    }];
    let inputs = [x];
    let mut plan = session.prepare_backend(&g, &inputs, 1, 64).unwrap();
    let steps = plan.steps().to_vec();
    let prediction = plan.resources();
    assert_eq!(steps.len(), 3);
    let cpu = cfg!(target_os = "macos");
    assert_eq!(steps[1].fallback, cpu.then_some(Fallback::Unsupported));
    if cpu {
        assert!(plan.execute(&inputs, &mut outputs, true).is_err());
    }
    plan.execute(&inputs, &mut outputs, !cpu).unwrap();
    drop(plan);
    assert_eq!(y, [1., 2., 3., 4.]);
    assert_eq!(session.resources(), prediction);
    assert_eq!(session.profile().len(), steps.len());
    for (actual, expected) in session.profile().iter().zip(&steps) {
        assert_eq!(actual.id, expected.id);
        assert_eq!(actual.on_device, expected.fallback.is_none());
        assert_eq!(
            (actual.uploaded, actual.downloaded),
            (expected.uploaded, expected.downloaded)
        );
    }
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn reject_late_fallback_without_device_work() {
    use tensor_engine_runtime::DeviceSession;
    let mut trace = Trace::new();
    let graph:Graph="(graph (per_row x Float32) (per_row y Float32) (let* ((a (add x x)) (b (add y y)) (c (mul b b)) (d (mul a a))) (output (add c d))))".parse().unwrap();
    let inputs = [
        batch(&[1], &[1., 2., 3.], false),
        batch(&[1], &[4., 5., 6.], false),
    ];
    let ty = inputs[0].descriptor.clone();
    let g = graph.resolve(&[ty.clone(), ty.clone()]).unwrap();
    for (budget, strict) in [(24, true), (24, false), (36, true)] {
        let mut data = [-1f32; 3];
        let mut outputs = [TensorBatchOutput {
            descriptor: ty.clone(),
            rows: 3,
            data: MutableBufferView::from_slice(&mut data),
        }];
        let mut session = DeviceSession::new(&mut trace);
        let mut plan = session.prepare_backend(&g, &inputs, 3, budget).unwrap();
        let resources = plan.resources();
        let result = plan.execute(&inputs, &mut outputs, strict);
        drop(plan);
        if budget == 24 && strict {
            assert!(result.unwrap_err().message().contains("Budget"));
            assert_eq!(data, [-1.; 3]);
            drop(session);
            assert!(trace.kernels.is_empty());
            assert_eq!((trace.uploads, trace.downloads), (0, 0));
        } else {
            result.unwrap();
            assert_eq!(session.resources(), resources);
            assert_eq!(data, [68., 116., 180.]);
        }
    }
}

#[cfg(not(all(target_os = "linux", feature = "rocm")))]
#[path = "common/transforms.rs"]
mod transforms;

#[cfg(not(all(target_os = "linux", feature = "rocm")))]
#[test]
#[cfg_attr(target_os = "linux", ignore = "needs a CUDA GPU")]
fn graph_transforms() {
    use tensor_engine_runtime::DeviceSession;
    let mut trace = Trace::new();
    for case in transforms::cases() {
        let expected = case.reference();
        for (tile, fuse) in [(case.rows, false), (case.rows, true)]
            .into_iter()
            .chain((case.rows > 4).then_some((4, true)))
        {
            let mut calls = 0;
            let actual = case.run(tile, |g, inputs, out| {
                let rows = inputs[0].rows;
                #[cfg(target_os = "macos")]
                let cache = tensor_engine_metal::Expressions::new(g, rows);
                #[cfg(target_os = "linux")]
                let cones = tensor_engine_cuda::Cones::new(g.graph());
                let mut session = DeviceSession::new(&mut trace.gpu);
                if fuse {
                    #[cfg(target_os = "macos")]
                    session.set_fusion(&cache);
                    #[cfg(target_os = "linux")]
                    session.set_fusion(tensor_engine_cuda::Expressions::new(&cones));
                }
                session.set_profiling(true);
                session.execute(g, inputs, &[], out, 1 << 24).unwrap();
                let p = session.profile();
                assert!(
                    p.iter().all(|op| op.on_device && op.shared_cpu_rows == 0),
                    "{p:?}"
                );
                assert_eq!(p.len(), if fuse { 3 } else { 5 }, "rows={rows} {p:?}");
                assert_eq!(
                    p.iter().filter(|op| op.fused.is_some()).count(),
                    usize::from(fuse)
                );
                if fuse {
                    let reduction = g.graph().outputs()[1];
                    assert!(p.iter().any(|op| op.id == reduction && op.fused.is_some()));
                }
                calls += p.len();
            });
            case.compare(
                &format!("gpu tile={tile} fusion={fuse} gpu_ops={calls}"),
                &expected,
                &actual,
            );
        }

        // Repeat the same budgets with and without ReduceSum support.
        for host_reduce in [false, true] {
            trace.host_reduce = host_reduce;
            for lines in [4 * case.height, 4, 5] {
                // Peak at the last branch: x, two full outputs, one reduced
                // column per line and the retained shared inputs.
                let budget = 4 * (case.weights.len() + case.width + lines * (3 * case.width + 1));
                trace.kernels.clear();
                let mut mode = String::new();
                let actual = case.run(case.rows, |g, inputs, out| {
                    let mut session = DeviceSession::new(&mut trace);
                    session.set_profiling(true);
                    let s = session
                        .execute_streaming(g, inputs, &[], out, budget)
                        .unwrap();
                    let p = session.profile();
                    let mut gpu = vec![];
                    for op in p {
                        if host_reduce && matches!(g.node(op.id), Node::ReduceSum { .. }) {
                            assert!(!op.on_device);
                        } else {
                            assert!(op.on_device);
                            gpu.push(op.id);
                        }
                    }
                    assert_eq!(p.len(), 5);
                    assert_eq!(gpu.len(), 5 - usize::from(host_reduce));
                    // A session profile only retains the final tile. Verify that
                    // each tile submitted the same operations to the backend.
                    assert_eq!(session.device().kernels, gpu.repeat(s.tiles));
                    if lines >= case.height {
                        assert_eq!(s.tile_rows, case.rows.min(4));
                        assert_eq!(s.tiles, case.rows.div_ceil(4));
                    } else {
                        assert_eq!(s.tile_extent, Some(lines));
                        assert_eq!(s.tiles, case.rows * case.height.div_ceil(lines));
                    }
                    let tiles = s.tiles;
                    let extent = s.tile_extent.unwrap_or(case.height);
                    let ops = session.device().kernels.len();
                    let placement = if host_reduce { "mixed" } else { "gpu-stream" };
                    let cpu = usize::from(host_reduce) * tiles;
                    mode = format!(
                        "{placement} budget={budget} extent={extent} tiles={tiles} gpu_ops={ops} \
                     cpu_reduce={cpu}"
                    );
                });
                case.compare(&mode, &expected, &actual);
            }
        }
    }
}
