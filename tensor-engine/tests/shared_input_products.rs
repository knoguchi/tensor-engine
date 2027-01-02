use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::{
    Cardinality, Graph, GraphBuilder, Node, ShapeConstraint, TensorType, UnaryOp,
};
use tensor_engine_runtime::execute;

struct Case {
    graph: Graph,
    types: Vec<TensorDescriptor>,
    data: Vec<Vec<f32>>,
}

impl Case {
    fn new(left: bool, rows: usize, k: usize, n: usize, packed: bool) -> Self {
        let mut b = GraphBuilder::new();
        let ty = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
        let x = b.input(ty.clone(), Cardinality::PerRow);
        let mut shapes = vec![if left { [k, n] } else { [n, k] }];
        let mut out = vec![];
        let bank = packed.then(|| {
            shapes.push(if left { [10, k] } else { [k, 10] });
            b.input(ty.clone(), Cardinality::Shared)
        });
        for (m, start) in [(2, 8), (5, 0), (3, 5)] {
            let w = if let Some(bank) = bank {
                b.slice(bank, usize::from(!left), start, m).unwrap()
            } else {
                shapes.push(if left { [m, k] } else { [k, m] });
                b.input(ty.clone(), Cardinality::Shared)
            };
            let y = if left { b.matmul(w, x) } else { b.matmul(x, w) }.unwrap();
            if m == 2 {
                out.push(b.unary(UnaryOp::Abs, y).unwrap());
            }
            out.push(y);
        }
        let graph = b.finish([out[2], out[0], out[3], out[1], out[2]]).unwrap();
        let data = shapes
            .iter()
            .enumerate()
            .map(|(i, [a, b])| {
                (0..a * b * if i == 0 { rows } else { 1 })
                    .map(|j| ((j * 13 + i * 7) % 31) as f32 - 15.)
                    .collect()
            })
            .collect();
        let types = shapes
            .into_iter()
            .map(|s| TensorDescriptor::new(DType::Float32, s))
            .collect();
        Self { graph, types, data }
    }
    fn inputs(&self, rows: usize) -> Vec<TensorBatch<'_>> {
        self.data
            .iter()
            .enumerate()
            .map(|(i, d)| TensorBatch {
                descriptor: self.types[i].clone(),
                rows,
                is_constant: i != 0,
                data: BufferView::from_slice(d),
            })
            .collect()
    }
    fn cpu(&self, g: &Graph, rows: usize) -> Vec<Vec<f32>> {
        let resolved = g.resolve(&self.types).unwrap();
        let desc = resolved.output_descriptors();
        let mut data: Vec<_> = desc
            .iter()
            .map(|t| vec![f32::NAN; t.byte_size(rows).unwrap() / 4])
            .collect();
        let mut outputs: Vec<_> = data
            .iter_mut()
            .zip(desc)
            .map(|(d, t)| TensorBatchOutput {
                descriptor: t.clone(),
                rows,
                data: MutableBufferView::from_slice(d),
            })
            .collect();
        execute(&resolved, &self.inputs(rows), &mut outputs).unwrap();
        data
    }
}

#[test]
fn unequal_branches_preserve_order_and_rows() {
    for left in [true, false] {
        let c = Case::new(left, 2, 7, 11, false);
        let g = c.graph.resolve(&c.types).unwrap();
        let expected = c.cpu(&c.graph, 2);
        assert!(g.shared_input_products(1).is_none());
        for width in [2, 3] {
            let (opt, s) = g.shared_input_products(width).unwrap();
            assert_eq!(s.products_saved, width - 1);
            assert_eq!(
                s.packed_bytes,
                if width == 2 { 7 * 7 * 4 } else { 10 * 7 * 4 }
            );
            assert_eq!(
                opt.nodes()
                    .filter(|(_, n)| matches!(n, Node::MatMul { .. }))
                    .count(),
                4 - width
            );
            assert_eq!(
                g.output_descriptors(),
                opt.resolve(&c.types).unwrap().output_descriptors()
            );
            assert_eq!(expected, c.cpu(&opt, 2));
        }
    }
}

#[cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
#[test]
#[ignore = "requires Metal or CUDA"]
// ResidentPipeline shares buffers through Arc, including on single-threaded Metal.
#[allow(clippy::arc_with_non_send_sync)]
fn resident_selection_and_fallback() {
    use std::sync::Arc;
    #[cfg(target_os = "linux")]
    use tensor_engine_cuda::Device as Gpu;
    #[cfg(target_os = "macos")]
    use tensor_engine_metal::Device as Gpu;
    use tensor_engine_runtime::{BatchDecision, Device, EvictionPolicy, ResidentPipeline};
    const LIMIT: usize = 32 << 20;
    for (left, packed) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut gpu = Gpu::new().unwrap();
        let mut cases = [
            Case::new(left, 1, 128, 256, packed),
            Case::new(left, 1, 128, 256, packed),
        ];
        for v in &mut cases[1].data[1] {
            *v = -*v;
        }
        let all_buffers = cases.each_ref().map(|c| {
            let buffers: Vec<_> = c
                .data
                .iter()
                .map(|v| {
                    Some(Arc::new(
                        Device::upload(&mut gpu, BufferView::from_slice(v)).unwrap(),
                    ))
                })
                .collect();
            buffers
        });
        let mut pipe =
            ResidentPipeline::new(gpu, LIMIT, EvictionPolicy::Lru, 4).with_batch_stages();
        // Exercise the rewrite on both backends regardless of calibration.
        pipe.set_projection_dispatch_cost(None);
        for (workspace, i) in [(0, 0), (LIMIT, 0), (LIMIT, 1)] {
            let c = &cases[i];
            let buffers = &all_buffers[i];
            pipe.set_batch_workspace(workspace);
            let expected = c.cpu(&c.graph, 1);
            let mut args = c.inputs(1);
            for a in &mut args {
                a.data = BufferView::from_bytes(&[]);
            }
            let out = pipe
                .submit(
                    1,
                    Case::new(left, 1, 128, 256, packed).graph,
                    &args,
                    buffers,
                    &[],
                    1,
                    LIMIT,
                )
                .unwrap();
            pipe.finish().unwrap();
            let stats = pipe.batch_stats();
            assert_eq!(
                stats.decision,
                if workspace == 0 {
                    BatchDecision::Budget
                } else {
                    BatchDecision::Selected
                }
            );
            if workspace != 0 {
                assert_eq!(stats.matrix_reuses, usize::from(packed));
                assert_eq!(stats.packed_bytes, if packed { 0 } else { 10 * 128 * 4 });
            }
            assert_eq!(stats.products_saved, if workspace == 0 { 0 } else { 2 });
            assert_eq!(
                (out.resources.uploaded_bytes, out.resources.downloaded_bytes),
                (0, 0)
            );
            assert_eq!(out.buffers.len(), expected.len());
            for (buf, reference) in out.buffers.iter().zip(expected) {
                let mut data = vec![f32::NAN; reference.len()];
                pipe.download_output(buf, &mut MutableBufferView::from_slice(&mut data))
                    .unwrap();
                assert!(data == reference);
            }
        }
        assert_eq!(pipe.batch_stats().hits, 1);
        // The same graph ID and shape must reconsider the decision after
        // calibration changes. A reused bank saves launches even at high cost.
        pipe.set_projection_dispatch_cost(Some((1 << 20, 2)));
        let c = &cases[0];
        let mut args = c.inputs(1);
        for a in &mut args {
            a.data = BufferView::from_bytes(&[]);
        }
        pipe.submit(
            1,
            Case::new(left, 1, 128, 256, packed).graph,
            &args,
            &all_buffers[0],
            &[],
            1,
            LIMIT,
        )
        .unwrap();
        pipe.finish().unwrap();
        assert_eq!(pipe.batch_stats().builds, 3);
        assert_eq!(
            pipe.batch_stats().products_saved,
            if packed { 2 } else { 0 }
        );
        pipe.set_projection_dispatch_cost(None);
        // A tiny activation cannot amortize concatenating three matrices.
        let small = Case::new(left, 1, 128, 2, false);
        let inputs = small.inputs(1);
        pipe.submit(
            2,
            Case::new(left, 1, 128, 2, false).graph,
            &inputs,
            &[],
            &[],
            1,
            LIMIT,
        )
        .unwrap();
        pipe.finish().unwrap();
        assert_eq!(pipe.batch_stats().decision, BatchDecision::PackingCost);
    }
}

#[test]
fn reordered_slices_and_gaps() {
    for left in [true, false] {
        let c = Case::new(left, 2, 7, 11, true);
        let g = c.graph.resolve(&c.types).unwrap();
        for cap in [2, 3] {
            let (graph, s) = g.shared_input_products(cap).unwrap();
            assert_eq!(
                (s.matrix_reuses, s.packed_bytes, s.products_saved),
                (1, 0, cap - 1)
            );
            assert!(!graph.nodes().any(|(_, n)| matches!(n, Node::Concat { .. })));
            assert_eq!(c.cpu(&graph, 2), c.cpu(&c.graph, 2));
        }
    }
    for second in [1, 3] {
        let mut b = GraphBuilder::new();
        let ty = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
        let x = b.input(ty.clone(), Cardinality::PerRow);
        let bank = b.input(ty, Cardinality::Shared);
        let products = [0, second].map(|start| {
            let w = b.slice(bank, 0, start, 2).unwrap();
            b.matmul(w, x).unwrap()
        });
        let graph = b.finish(products).unwrap();
        let types = [[7, 11], [5, 7]].map(|s| TensorDescriptor::new(DType::Float32, s));
        assert!(
            graph
                .resolve(&types)
                .unwrap()
                .shared_input_products(2)
                .is_none()
        );
    }
}

#[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
#[test]
#[ignore = "CUDA resident latency comparison"]
fn compare_shared_products() {
    use std::{sync::Arc, time::Instant};
    use tensor_engine_cuda::Device as Gpu;
    use tensor_engine_runtime::{Device, EvictionPolicy, ResidentPipeline};
    const LIMIT: usize = 64 << 20;
    println!(
        "sample,weights_left,packed,k,positions,round,batched,ns,products_saved,peak_bytes,packed_bytes"
    );
    for (k, n) in [(128, 256), (512, 1024)] {
        for (left, packed) in [(true, true), (true, false), (false, true), (false, false)] {
            let c = Case::new(left, 1, k, n, packed);
            let expected = c.cpu(&c.graph, 1);
            let mut args = c.inputs(1);
            for a in &mut args {
                a.data = BufferView::from_bytes(&[]);
            }
            let mut gpu = Gpu::new().unwrap();
            let buffers: Vec<_> = c
                .data
                .iter()
                .map(|v| {
                    Some(Arc::new(
                        Device::upload(&mut gpu, BufferView::from_slice(v)).unwrap(),
                    ))
                })
                .collect();
            let mut pipe =
                ResidentPipeline::new(gpu, LIMIT, EvictionPolicy::Lru, 4).with_batch_stages();
            for round in 0..54 {
                for mode in [round % 2, 1 - round % 2] {
                    pipe.set_batch_workspace(mode * LIMIT);
                    let g = Case::new(left, 1, k, n, packed).graph;
                    let start = Instant::now();
                    let out = pipe.submit(1, g, &args, &buffers, &[], 1, LIMIT).unwrap();
                    pipe.finish().unwrap();
                    let ns = start.elapsed().as_nanos();
                    let stats = pipe.batch_stats();
                    assert_eq!(
                        (out.resources.uploaded_bytes, out.resources.downloaded_bytes),
                        (0, 0)
                    );
                    let expected_saved = if !packed && !left && k == 128 {
                        0
                    } else {
                        mode * 2
                    };
                    assert_eq!(
                        stats.products_saved, expected_saved,
                        "left={left} packed={packed} k={k}"
                    );
                    if round == 0 || round == 53 {
                        assert_eq!(out.buffers.len(), expected.len());
                        for (buf, reference) in out.buffers.iter().zip(&expected) {
                            let mut data = vec![f32::NAN; reference.len()];
                            pipe.download_output(
                                buf,
                                &mut MutableBufferView::from_slice(&mut data),
                            )
                            .unwrap();
                            assert_eq!(&data, reference);
                        }
                    }
                    if round >= 4 {
                        println!(
                            "sample,{left},{packed},{k},{n},{round},{mode},{ns},{},{},{}",
                            stats.products_saved, out.resources.peak_bytes, stats.packed_bytes
                        );
                    }
                }
            }
        }
    }
}
