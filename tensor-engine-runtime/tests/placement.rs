//! The device has its own allocations. Check bytes in flight and the exact
//! transfers, as well as the numbers produced by each mixed execution.
use std::{cell::Cell, rc::Rc};
use tensor_engine_core::{
    BufferView, DType, Encoding, ErrorCode, MutableBufferView, Q8Block, TensorBatch,
    TensorBatchOutput, TensorDescriptor, TensorError,
};
use tensor_engine_ir::{
    BinaryOp::Add, Cardinality, Dim, Graph, GraphBuilder, Node, ShapeConstraint, TensorType,
    UnaryOp::Sqrt, ValueId,
};
use tensor_engine_runtime::{Device, DeviceOp, execute, execute_on};

#[derive(Debug, PartialEq)]
enum Event {
    Upload(Vec<f32>),
    Download(Vec<f32>),
    Add(ValueId),
}
use Event::{Add as Ran, Download, Upload};

struct Allocation {
    values: Vec<f32>,
    live: Rc<Cell<usize>>,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.live.set(self.live.get() - self.values.len() * 4);
    }
}

#[derive(Default)]
struct Mock {
    events: Vec<Event>,
    prefetched: Vec<(usize, Vec<f32>)>,
    early_inputs: Vec<(usize, usize)>,
    live: Rc<Cell<usize>>,
    peak: usize,
    queued: usize,
    drains: usize,
    workspace: usize,
    matmul: bool,
    fusion_builds: Rc<Cell<usize>>,
    fail: Option<&'static str>,
}

impl Mock {
    fn allocate(&mut self, values: Vec<f32>, extra: usize) -> Allocation {
        self.live.set(self.live.get() + values.len() * 4);
        self.peak = self.peak.max(self.live.get() + extra);
        Allocation {
            values,
            live: Rc::clone(&self.live),
        }
    }

    fn check(&self, stage: &str) -> Result<(), TensorError> {
        if self.fail == Some(stage) {
            return Err(TensorError::new(ErrorCode::Internal, stage));
        }
        Ok(())
    }
}

impl Device for Mock {
    fn resident_fusion(
        &self,
        graph: &tensor_engine_ir::ResolvedGraph<'_>,
        rows: usize,
    ) -> Option<Box<dyn tensor_engine_runtime::Fusion<Self> + Send>> {
        use tensor_engine_runtime::{Fusion, Replacement};
        struct Double {
            input: ValueId,
            root: ValueId,
            width: usize,
            rows: usize,
            compiled: Cell<bool>,
        }
        impl Fusion<Mock> for Double {
            fn select(
                &self,
                _: &tensor_engine_ir::ResolvedGraph<'_>,
                id: ValueId,
            ) -> Option<Replacement> {
                (id == self.root).then(|| {
                    self.compiled.set(true);
                    Replacement {
                        name: "double",
                        inputs: vec![self.input, self.input],
                    }
                })
            }
            fn select_batch(
                &self,
                graph: &tensor_engine_ir::ResolvedGraph<'_>,
                id: ValueId,
                rows: usize,
            ) -> Option<Replacement> {
                assert_eq!(rows, self.rows);
                self.select(graph, id)
            }
            fn compute(
                &self,
                device: &mut Mock,
                op: &DeviceOp<'_>,
                buffers: &[&Allocation],
            ) -> Result<Allocation, TensorError> {
                assert!(self.compiled.get(), "cached plan lost its compiled program");
                assert_eq!(op.output.shape, [self.width]);
                assert_eq!(op.rows, self.rows);
                assert_eq!(buffers.len(), 2);
                Ok(device.allocate(buffers[0].values.iter().map(|v| 2. * v).collect(), 0))
            }
        }
        let root = graph.graph().outputs()[0];
        let Node::Binary { lhs, rhs, op: Add } = *graph.graph().node(root) else {
            return None;
        };
        if lhs != rhs {
            return None;
        }
        self.fusion_builds.set(self.fusion_builds.get() + 1);
        Some(Box::new(Double {
            input: lhs,
            root,
            width: graph.descriptor(root)?.shape[0],
            rows,
            compiled: Cell::new(false),
        }))
    }

    fn supports_resident_queue(&self) -> bool {
        true
    }
    type Buffer = Allocation;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        if self.matmul && matches!(op.node, Node::MatMul { .. }) {
            let plain = op.operands.iter().all(|v| v.descriptor.plain().is_some());
            return plain.then_some(self.workspace);
        }
        if matches!(op.node, Node::Binary { op: Add, .. })
            && op.output.dtype == DType::Float32
            && op
                .operands
                .iter()
                .all(|input| input.descriptor == op.output)
        {
            Some(self.workspace)
        } else {
            None
        }
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<Allocation, TensorError> {
        let values = data.as_slice::<f32>()?.to_vec();
        self.events.push(Upload(values.clone()));
        self.check("upload")?;
        Ok(self.allocate(values, 0))
    }

    fn prefetch_input(
        &mut self,
        data: BufferView<'_>,
        limit: usize,
    ) -> Result<Option<Allocation>, TensorError> {
        self.check("input prefetch")?;
        assert!(data.byte_len() <= limit);
        self.early_inputs.push((self.queued, data.byte_len()));
        self.upload(data).map(Some)
    }

    fn prefetch(&mut self, buffer: &mut Allocation, _limit: usize) -> Result<bool, TensorError> {
        self.check("prefetch")?;
        self.prefetched
            .push((self.events.len(), buffer.values.clone()));
        Ok(true)
    }

    fn download(&mut self, buffer: &Allocation, data: &mut [u8]) -> Result<(), TensorError> {
        self.events.push(Download(buffer.values.clone()));
        self.check("download")?;
        assert_eq!(data.len(), buffer.values.len() * 4);
        for (dst, x) in data.as_chunks_mut::<4>().0.iter_mut().zip(&buffer.values) {
            dst.copy_from_slice(&x.to_ne_bytes());
        }
        Ok(())
    }

    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Allocation],
    ) -> Result<Allocation, TensorError> {
        self.queued += 1;
        self.compute(op, inputs)
    }

    fn finish(&mut self) -> Result<(), TensorError> {
        self.drains += 1;
        self.check("finish")
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Allocation],
    ) -> Result<Allocation, TensorError> {
        self.events.push(Ran(op.id));
        self.check("compute")?;
        let width = op.output.byte_size(1)? / 4;
        if matches!(op.node, Node::MatMul { .. }) {
            let k = op.operands[0].descriptor.shape[0];
            let mut values = Vec::new();
            for row in inputs[0].values.chunks_exact(k) {
                for col in 0..width {
                    values.push(
                        row.iter()
                            .enumerate()
                            .map(|(i, x)| x * inputs[1].values[i * width + col])
                            .sum(),
                    );
                }
            }
            return Ok(self.allocate(values, self.workspace));
        }
        let get = |i: usize, index: usize| {
            let view = &op.operands[i];
            let at = if view.is_constant {
                index % width
            } else {
                index
            };
            inputs[i].values[view.offset / 4 + at]
        };
        let values = (0..width * op.rows)
            .map(|i| get(0, i) + get(1, i))
            .collect();
        Ok(self.allocate(values, self.workspace))
    }
}

fn input(g: &mut GraphBuilder, cardinality: Cardinality) -> ValueId {
    g.input(
        TensorType::new(DType::Float32, ShapeConstraint::Unknown),
        cardinality,
    )
}

fn batch(data: &[f32], rows: usize, constant: bool) -> TensorBatch<'_> {
    let width = if constant {
        data.len()
    } else {
        data.len() / rows.max(1)
    };
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [width]),
        data: BufferView::from_slice(data),
        rows,
        is_constant: constant,
    }
}

fn run(
    graph: &Graph,
    inputs: &[TensorBatch<'_>],
    device: &mut Mock,
    budget: usize,
) -> Result<Vec<Vec<f32>>, TensorError> {
    let types: Vec<_> = inputs.iter().map(|x| x.descriptor.clone()).collect();
    let resolved = graph.resolve(&types)?;
    let rows = inputs[0].rows;
    let mut evaluate = |mixed| {
        let mut data: Vec<_> = resolved
            .output_descriptors()
            .iter()
            .map(|d| vec![f32::NAN; d.byte_size(rows).unwrap() / 4])
            .collect();
        let mut outputs: Vec<_> = resolved
            .output_descriptors()
            .iter()
            .zip(&mut data)
            .map(|(d, buf)| TensorBatchOutput {
                descriptor: d.clone(),
                rows,
                data: MutableBufferView::from_slice(buf),
            })
            .collect();
        if mixed {
            execute_on(&resolved, inputs, &mut outputs, device, budget)?;
        } else {
            execute(&resolved, inputs, &mut outputs)?;
        }
        Ok::<_, TensorError>(data)
    };
    let expected = evaluate(false)?;
    let actual = evaluate(true)?;
    assert_eq!(actual, expected);
    assert_eq!(device.live.get(), 0);
    assert!(device.peak <= budget);
    Ok(actual)
}

#[test]
fn live_branch_spills_and_returns_only_at_its_next_device_use() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let y = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let b = g.binary(Add, y, y).unwrap();
    let c = g.binary(Add, b, b).unwrap();
    let d = g.binary(Add, a, a).unwrap();
    let sum = g.binary(Add, c, d).unwrap();
    let graph = g.finish([sum]).unwrap();
    let mut device = Mock::default();
    let inputs = [batch(&[1.], 1, false), batch(&[3.], 1, false)];
    assert_eq!(run(&graph, &inputs, &mut device, 8).unwrap(), [vec![16.]]);
    // The final sum requires 12 bytes and runs on the host.
    assert_eq!(
        device.events,
        [
            Upload(vec![1.]),
            Ran(a),
            Download(vec![2.]),
            Upload(vec![3.]),
            Ran(b),
            Ran(c),
            Download(vec![12.]),
            Upload(vec![2.]),
            Ran(d),
            Download(vec![4.])
        ]
    );
    assert_eq!(device.peak, 8);
}

#[test]
fn unsupported_middle_node_crosses_the_boundary_and_resumes() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let root = g.unary(Sqrt, a).unwrap();
    let b = g.binary(Add, root, root).unwrap();
    let graph = g.finish([b]).unwrap();
    let mut device = Mock::default();
    run(&graph, &[batch(&[8.], 1, false)], &mut device, 8).unwrap();
    assert_eq!(
        device.events,
        [
            Upload(vec![8.]),
            Ran(a),
            Download(vec![16.]),
            Upload(vec![4.]),
            Ran(b),
            Download(vec![8.])
        ]
    );
}

#[test]
fn nested_views_pin_one_owner_and_export_shared_outputs_once() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::Shared);
    let a = g.binary(Add, x, x).unwrap();
    let slice = g.slice(a, 0, 1, 3).unwrap();
    let view = g.reshape(slice, [Dim::Fixed(3)]).unwrap();
    let left = g.slice(view, 0, 0, 2).unwrap();
    let right = g.slice(view, 0, 1, 2).unwrap();
    let b = g.binary(Add, left, right).unwrap();
    let graph = g.finish([right, b, b]).unwrap();
    let mut device = Mock::default();
    let result = run(
        &graph,
        &[batch(&[1., 2., 3., 4.], 3, true)],
        &mut device,
        32,
    )
    .unwrap();
    assert_eq!(result[0], [6., 8., 6., 8., 6., 8.]);
    assert_eq!(result[1], [10., 14., 10., 14., 10., 14.]);
    assert_eq!(
        device.events,
        [
            Upload(vec![1., 2., 3., 4.]),
            Ran(a),
            Ran(b),
            Download(vec![2., 4., 6., 8.]),
            Download(vec![10., 14.])
        ]
    );
}

/// A result goes straight into its output only if it is stored in the same
/// form. The others take the way through the host.
#[test]
fn per_row_shared_and_repeated_outputs_reach_the_caller() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let s = input(&mut g, Cardinality::Shared);
    let per_row = g.binary(Add, x, x).unwrap();
    let shared = g.binary(Add, s, s).unwrap();
    let repeated = g.binary(Add, x, s).unwrap();
    let graph = g.finish([per_row, shared, repeated, repeated]).unwrap();
    for (x, rows) in [(&[1., 2.][..], 1), (&[1., 2., 3., 4.], 2)] {
        let inputs = [batch(x, rows, false), batch(&[10., 20.], rows, true)];
        let mut device = Mock::default();
        run(&graph, &inputs, &mut device, 1024).unwrap();
        let downloads = |event: &&Event| matches!(event, Download(_));
        assert_eq!(device.events.iter().filter(downloads).count(), 3);
    }
}

#[test]
fn constant_storage_workspace_and_budget_boundaries() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let y = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, y).unwrap();
    let graph = g.finish([a]).unwrap();
    let inputs = [batch(&[3.], 2, true), batch(&[1., 2.], 2, false)];
    for (workspace, budget) in [(0, 0), (5, 24), (usize::MAX, usize::MAX)] {
        let mut device = Mock {
            workspace,
            ..Mock::default()
        };
        run(&graph, &inputs, &mut device, budget).unwrap();
        assert!(device.events.is_empty());
    }
    let mut device = Mock {
        workspace: 5,
        ..Mock::default()
    };
    run(&graph, &inputs, &mut device, 25).unwrap();
    assert_eq!(device.peak, 25);
    assert_eq!(
        device.events,
        [
            Upload(vec![3.]),
            Upload(vec![1., 2.]),
            Ran(a),
            Download(vec![4., 5.])
        ]
    );
}

#[test]
fn failed_device_calls_release_allocations_and_propagate() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let graph = g.finish([a]).unwrap();
    for stage in ["upload", "compute", "download", "finish"] {
        let mut device = Mock {
            fail: Some(stage),
            ..Mock::default()
        };
        let error = run(&graph, &[batch(&[1.], 1, false)], &mut device, 8).unwrap_err();
        assert_eq!(error.message(), stage);
        assert_eq!(device.drains, 1);
        assert_eq!(device.live.get(), 0);
    }
}

#[test]
fn evict_a_reusable_host_copy_before_a_live_device_only_output() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let y = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let b = g.binary(Add, y, y).unwrap();
    let c = g.binary(Add, x, b).unwrap();
    let graph = g.finish([a, c]).unwrap();
    let mut device = Mock::default();
    run(
        &graph,
        &[batch(&[2.], 1, false), batch(&[3.], 1, false)],
        &mut device,
        12,
    )
    .unwrap();
    // x is available on the host. Spill a only when c needs three buffers.
    assert_eq!(
        device.events,
        [
            Upload(vec![2.]),
            Ran(a),
            Upload(vec![3.]),
            Ran(b),
            Download(vec![4.]),
            Upload(vec![2.]),
            Ran(c),
            Download(vec![8.])
        ]
    );
}

#[test]
fn prefer_the_farthest_next_read_when_both_copies_are_live() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let y = input(&mut g, Cardinality::PerRow);
    let z = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let b = g.binary(Add, y, y).unwrap();
    let c = g.binary(Add, z, z).unwrap();
    let d = g.binary(Add, a, c).unwrap();
    let e = g.binary(Add, b, d).unwrap();
    let graph = g.finish([e]).unwrap();
    let mut device = Mock::default();
    let inputs = [
        batch(&[1.], 1, false),
        batch(&[2.], 1, false),
        batch(&[3.], 1, false),
    ];
    run(&graph, &inputs, &mut device, 12).unwrap();
    assert_eq!(
        device.events,
        [
            Upload(vec![1.]),
            Ran(a),
            Upload(vec![2.]),
            Ran(b),
            Download(vec![4.]),
            Upload(vec![3.]),
            Ran(c),
            Ran(d),
            Upload(vec![4.]),
            Ran(e),
            Download(vec![12.])
        ]
    );
}

#[test]
fn empty_batches_and_dead_nodes_do_not_touch_the_device() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let _dead = g.binary(Add, x, x).unwrap();
    let a = g.unary(Sqrt, x).unwrap();
    let graph = g.finish([a]).unwrap();
    let mut device = Mock::default();
    run(&graph, &[batch(&[4.], 1, false)], &mut device, 32).unwrap();
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    run(
        &g.finish([a]).unwrap(),
        &[batch(&[], 0, false)],
        &mut device,
        32,
    )
    .unwrap();
    assert!(device.events.is_empty());
}

#[test]
fn device_output_spilled_before_export_still_reaches_the_caller() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let y = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let b = g.binary(Add, y, y).unwrap();
    let graph = g.finish([a, b]).unwrap();
    let inputs = [batch(&[1.], 1, false), batch(&[2.], 1, false)];
    for budget in 0..=16 {
        let mut device = Mock::default();
        assert_eq!(
            run(&graph, &inputs, &mut device, budget).unwrap(),
            [vec![2.], vec![4.]]
        );
    }
}

#[test]
fn implicit_matrix_selection_reads_the_real_storage_on_the_host() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let matrices = input(&mut g, Cardinality::Shared);
    let indices = g.input(
        TensorType::new(DType::UInt32, ShapeConstraint::Unknown),
        Cardinality::Shared,
    );
    let doubled = g.binary(Add, matrices, matrices).unwrap();
    let selected = g.gather(doubled, indices, 0).unwrap();
    let product = g.matmul(x, selected).unwrap();
    let result = g.binary(Add, product, product).unwrap();
    let graph = g.finish([result]).unwrap();
    let mut lhs = batch(&[2.], 1, false);
    lhs.descriptor.shape = vec![1, 1];
    let mut rhs = batch(&[3., 5.], 1, true);
    rhs.descriptor.shape = vec![2, 1, 1];
    let selection = TensorBatch {
        descriptor: TensorDescriptor::new(DType::UInt32, [1]),
        data: BufferView::from_slice(&[1u32]),
        rows: 1,
        is_constant: true,
    };
    let mut device = Mock::default();
    let output = run(&graph, &[lhs, rhs, selection], &mut device, 16).unwrap();
    assert_eq!(output, [vec![40.]]);
    assert_eq!(
        device.events,
        [
            Upload(vec![3., 5.]),
            Ran(doubled),
            Download(vec![6., 10.]),
            Upload(vec![20.]),
            Ran(result),
            Download(vec![40.])
        ]
    );
}

#[test]
fn session_reuses_only_matching_shared_inputs() {
    let mut g = GraphBuilder::new();
    let w = input(&mut g, Cardinality::Shared);
    let x = input(&mut g, Cardinality::PerRow);
    let y = g.binary(Add, x, w).unwrap();
    let graph = g.finish([y]).unwrap();
    let mut device = Mock {
        workspace: 4,
        ..Mock::default()
    };
    let live = device.live.clone();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut device);
    let mut call = |w: &[f32], x: &[f32], key, budget, expected_uploads, cached| {
        let rows = x.len() / w.len();
        let inputs = [batch(w, rows, true), batch(x, rows, false)];
        let resolved = graph
            .resolve(&[inputs[0].descriptor.clone(), inputs[1].descriptor.clone()])
            .unwrap();
        let mut data = vec![f32::NAN; x.len()];
        let offset = session.device().events.len();
        session
            .execute(
                &resolved,
                &inputs,
                &[key, Some([9; 16])],
                &mut [TensorBatchOutput {
                    descriptor: inputs[1].descriptor.clone(),
                    rows,
                    data: MutableBufferView::from_slice(&mut data),
                }],
                budget,
            )
            .unwrap();
        assert_eq!(
            session.device().events[offset..]
                .iter()
                .filter(|e| matches!(e, Upload(_)))
                .count(),
            expected_uploads
        );
        assert_eq!(session.cached_bytes(), cached);
        assert_eq!(live.get(), cached);
        for (i, v) in data.iter().enumerate() {
            assert_eq!(*v, x[i] + w[i % w.len()]);
        }
    };
    let key = Some([1; 16]);
    call(&[5.], &[1.], key, 16, 2, 4);
    call(&[5.], &[2., 3.], key, 24, 1, 4);
    call(&[6.], &[4.], Some([2; 16]), 16, 2, 4);
    call(&[6.], &[4.], None, 16, 2, 0);
    call(&[5., 4.], &[1., 2.], key, 28, 2, 8);
    call(&[5.], &[3.], key, 16, 2, 4);
    // Even a hit cannot make the output and workspace fit.
    call(&[5.], &[3.], key, 15, 0, 4);
    call(&[5.], &[3.], key, 3, 0, 0);
    call(&[5.], &[3.], key, 16, 2, 4);
    call(&[5.], &[3.], key, 0, 0, 0);
    assert_eq!(session.device().peak, 28);
}

#[test]
fn retained_weights_yield_to_workspace_and_release_on_failure() {
    let mut g = GraphBuilder::new();
    let w = input(&mut g, Cardinality::Shared);
    let x = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, w).unwrap();
    let b = g.binary(Add, a, a).unwrap();
    let c = g.binary(Add, a, b).unwrap();
    let graph = g.finish([c]).unwrap();
    let inputs = [batch(&[2.], 1, true), batch(&[1.], 1, false)];
    let desc = inputs[0].descriptor.clone();
    let resolved = graph.resolve(&[desc.clone(), desc.clone()]).unwrap();
    let mut device = Mock {
        workspace: 4,
        ..Mock::default()
    };
    let live = device.live.clone();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut device);
    let mut data = [0f32];
    let mut outputs = [TensorBatchOutput {
        descriptor: desc,
        rows: 1,
        data: MutableBufferView::from_slice(&mut data),
    }];
    let mut peak = 0;
    for (budget, retained) in [(16, 0), (20, 4), (16, 0), (20, 4)] {
        session
            .execute(&resolved, &inputs, &[Some([3; 16])], &mut outputs, budget)
            .unwrap();
        assert_eq!(live.get(), retained);
        assert_eq!(session.cached_bytes(), retained);
        assert_eq!(session.resources().peak_bytes, budget);
        assert_eq!(session.resources().spill_bytes, 0);
        peak = peak.max(budget);
        assert_eq!(session.device().peak, peak);
    }
    assert!(
        session
            .execute(&resolved, &[], &[], &mut outputs, 20)
            .is_err()
    );
    assert_eq!(live.get(), 0);
    session
        .execute(&resolved, &inputs, &[Some([3; 16])], &mut outputs, 20)
        .unwrap();
    session.clear();
    assert_eq!(live.get(), 0);
    session
        .execute(&resolved, &inputs, &[Some([3; 16])], &mut outputs, 20)
        .unwrap();
    drop(session);
    assert_eq!(live.get(), 0);
    assert_eq!(data, [9.]);
}

#[test]
fn deferred_error_discards_cached_weights_after_a_chain() {
    let mut g = GraphBuilder::new();
    let w = input(&mut g, Cardinality::Shared);
    let twice = g.binary(Add, w, w).unwrap();
    let four = g.binary(Add, twice, twice).unwrap();
    let graph = g.finish([four]).unwrap();
    let arg = batch(&[2.], 1, true);
    let resolved = graph
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let mut out = [0f32];
    let mut outputs = [TensorBatchOutput {
        descriptor: arg.descriptor.clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut out),
    }];
    let mut gpu = Mock {
        fail: Some("finish"),
        ..Mock::default()
    };
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    let err = session
        .execute(&resolved, &[arg], &[Some([1; 16])], &mut outputs, 16)
        .unwrap_err();
    assert_eq!(err.message(), "finish");
    assert_eq!(session.cached_bytes(), 0);
    assert_eq!(session.device().live.get(), 0);
    assert_eq!((session.device().queued, session.device().drains), (2, 1));
}

#[test]
fn profile_attributes_transfers_and_resets_per_call() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let product = g.binary(Add, x, x).unwrap();
    let root = g.unary(Sqrt, product).unwrap();
    let graph = g.finish([root]).unwrap();
    let arg = batch(&[8.], 1, false);
    let resolved = graph
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let mut data = [0f32];
    let mut out = [TensorBatchOutput {
        descriptor: arg.descriptor.clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut data),
    }];
    let mut gpu = Mock::default();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    session.set_profiling(true);
    for budget in [8, 0] {
        session
            .execute(&resolved, std::slice::from_ref(&arg), &[], &mut out, budget)
            .unwrap();
        let [a, b] = session.profile() else {
            panic!("expected two nodes")
        };
        assert_eq!((a.id, b.id), (product, root));
        assert_eq!((a.on_device, b.on_device), (budget > 0, false));
        assert_eq!(
            (a.uploaded, b.downloaded),
            if budget > 0 { (4, 4) } else { (0, 0) }
        );
        assert_eq!((a.downloaded, b.uploaded), (0, 0));
    }
    assert_eq!((session.device().queued, session.device().drains), (0, 0));
    session.set_profiling(false);
    session
        .execute(&resolved, &[arg], &[], &mut out, 8)
        .unwrap();
    assert!(session.profile().is_empty());
    assert_eq!(data, [4.]);
}

#[test]
fn host_input_policy_releases_one_weight_and_allows_later_device_steps() {
    let mut g = GraphBuilder::new();
    let w = input(&mut g, Cardinality::Shared);
    let x = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, w, x).unwrap();
    let b = g.binary(Add, a, x).unwrap();
    let graph = g.finish([b]).unwrap();
    let args = [batch(&[1.], 1, true), batch(&[2.], 1, false)];
    let desc = args[0].descriptor.clone();
    let resolved = graph.resolve(&[desc.clone(), desc.clone()]).unwrap();
    let mut gpu = Mock::default();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    session.set_profiling(true);
    let mut data = [0f32];
    let mut outputs = [TensorBatchOutput {
        descriptor: desc,
        rows: 1,
        data: MutableBufferView::from_slice(&mut data),
    }];
    for pinned in [false, true, false] {
        session.set_host_inputs(pinned.then_some(0));
        if pinned {
            assert_eq!(session.cached_bytes(), 0);
        }
        session
            .execute(&resolved, &args, &[Some([1; 16])], &mut outputs, 32)
            .unwrap();
        assert_eq!(session.cached_bytes(), if pinned { 0 } else { 4 });
        let [first, second] = session.profile() else {
            panic!("expected two steps")
        };
        assert_eq!(first.on_device, !pinned);
        assert!(second.on_device);
    }
    assert_eq!(data, [5.]);
}

#[test]
fn replacements_respect_other_readers_budget_and_host_inputs() {
    use tensor_engine_ir::ResolvedGraph;
    use tensor_engine_runtime::{DeviceSession, Fusion, Replacement};
    struct Triple(ValueId, ValueId);
    impl Fusion<Mock> for Triple {
        fn select(&self, _: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
            (id == self.1).then(|| Replacement {
                name: "triple",
                inputs: vec![self.0],
            })
        }
        fn compute(
            &self,
            device: &mut Mock,
            op: &DeviceOp<'_>,
            buffers: &[&Allocation],
        ) -> Result<Allocation, TensorError> {
            assert_eq!(op.id, self.1);
            assert_eq!(buffers.len(), 1);
            Ok(device.allocate(buffers[0].values.iter().map(|v| 3. * v).collect(), 0))
        }
    }
    for shared in [false, true] {
        let mut g = GraphBuilder::new();
        let x = input(&mut g, Cardinality::PerRow);
        let twice = g.binary(Add, x, x).unwrap();
        let triple = g.binary(Add, twice, x).unwrap();
        let result = if shared {
            g.binary(Add, triple, twice).unwrap()
        } else {
            triple
        };
        let graph = g.finish([result]).unwrap();
        let inputs = [batch(&[2.], 1, false)];
        let types = [inputs[0].descriptor.clone()];
        let resolved = graph.resolve(&types).unwrap();
        let mut device = Mock::default();
        let mut session = DeviceSession::new(&mut device);
        session.set_fusion(Triple(x, triple));
        session.set_profiling(true);
        // Legacy extensions must never see a batch they did not opt into.
        let mut two = [0f32; 2];
        session
            .execute(
                &resolved,
                &[batch(&[2., 3.], 2, false)],
                &[],
                &mut [TensorBatchOutput {
                    descriptor: types[0].clone(),
                    rows: 2,
                    data: MutableBufferView::from_slice(&mut two),
                }],
                64,
            )
            .unwrap();
        assert!(session.profile().iter().all(|op| op.fused.is_none()));
        assert_eq!(two, if shared { [10., 15.] } else { [6., 9.] });
        for (budget, pinned) in [(7, false), (8, false), (16, true), (16, false)] {
            session.set_host_inputs(pinned.then_some(0));
            let mut data = [0f32];
            let mut outputs = [TensorBatchOutput {
                descriptor: types[0].clone(),
                rows: 1,
                data: MutableBufferView::from_slice(&mut data),
            }];
            session
                .execute(&resolved, &inputs, &[], &mut outputs, budget)
                .unwrap();
            assert_eq!(data[0], if shared { 10. } else { 6. });
            let fused = budget >= 8 && !pinned;
            assert_eq!(
                session
                    .profile()
                    .iter()
                    .any(|op| op.fused == Some("triple")),
                fused
            );
            assert_eq!(
                session.profile().iter().any(|op| op.id == twice),
                shared || !fused
            );
        }
    }
}

#[test]
fn cost_model_accounts_for_fan_out_views_and_output_transfer() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};
    let mut b = GraphBuilder::new();
    let x = input(&mut b, Cardinality::PerRow);
    let a = b.binary(Add, x, x).unwrap();
    let view = b.reshape(a, [Dim::Fixed(1)]).unwrap();
    let left = b.binary(Add, view, view).unwrap();
    let right = b.binary(Add, a, a).unwrap();
    let sum = b.binary(Add, left, right).unwrap();
    let g = b.finish([sum]).unwrap();
    let args = [batch(&[1.], 1, false)];
    let graph = g.resolve(&[args[0].descriptor.clone()]).unwrap();
    // One operation would lose (10+1+10 > 7). Four sharing an upload
    // and download win (10+4+10 < 28).
    let mut model = CostModel::default();
    model.operation(Operation::Add, (1, 1, 1), 7, 1);
    model.upload(4, 10);
    model.download(4, 10);
    let mut device = Mock::default();
    let mut session = DeviceSession::new(&mut device);
    session.set_cost_model(Some(model.into()));
    let mut data = [0f32];
    let mut execute = |session: &mut DeviceSession<'_, Mock>, budget| {
        let out = TensorBatchOutput {
            descriptor: args[0].descriptor.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut data),
        };
        session
            .execute(&graph, &args, &[], &mut [out], budget)
            .unwrap();
        assert_eq!(data, [8.]);
    };
    execute(&mut session, 12);
    assert_eq!(
        session.device().events,
        [
            Upload(vec![1.]),
            Ran(a),
            Ran(left),
            Ran(right),
            Ran(sum),
            Download(vec![8.])
        ]
    );
    execute(&mut session, 7);
    assert_eq!(session.device().queued, 4);
    session.set_host_inputs([0]);
    execute(&mut session, 12);
    assert_eq!(session.device().queued, 7);
    session.set_host_inputs([]);
    session.set_cost_model(Some(CostModel::default().into()));
    execute(&mut session, 12);
    assert_eq!(session.device().queued, 11);
}

#[test]
fn costs_prefer_host_for_an_isolated_operation() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};
    let mut b = GraphBuilder::new();
    let x = input(&mut b, Cardinality::PerRow);
    let y = b.binary(Add, x, x).unwrap();
    let g = b.finish([y]).unwrap();
    let args = [batch(&[2.], 1, false)];
    let graph = g.resolve(&[args[0].descriptor.clone()]).unwrap();
    let mut model = CostModel::default();
    model.operation(Operation::Add, (1, 1, 1), 7, 1);
    model.upload(4, 4);
    model.download(4, 4);
    let mut device = Mock::default();
    let mut session = DeviceSession::new(&mut device);
    session.set_cost_model(Some(model.into()));
    let mut data = [0f32];
    let out = TensorBatchOutput {
        descriptor: args[0].descriptor.clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut data),
    };
    session.execute(&graph, &args, &[], &mut [out], 64).unwrap();
    assert_eq!(data, [4.]);
    assert!(session.device().events.is_empty());
}

#[test]
fn cost_model_charges_a_shared_upload_only_once_for_two_branches() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};
    let mut b = GraphBuilder::new();
    let x = input(&mut b, Cardinality::PerRow);
    let a = b.binary(Add, x, x).unwrap();
    let c = b.binary(Add, x, x).unwrap();
    let g = b.finish([a, c]).unwrap();
    let args = [batch(&[3.], 1, false)];
    let graph = g.resolve(&[args[0].descriptor.clone()]).unwrap();
    // Each isolated branch costs 9 on GPU vs 7 on CPU. Sharing the
    // upload lowers the two-branch GPU cost to 12 instead of 18.
    let mut costs = CostModel::default();
    costs.operation(Operation::Add, (1, 1, 1), 7, 1);
    costs.upload(4, 6);
    costs.download(4, 2);
    let mut device = Mock::default();
    let mut session = DeviceSession::new(&mut device);
    session.set_cost_model(Some(costs.into()));
    let mut data = [0f32; 2];
    let mut outputs = data
        .iter_mut()
        .map(|v| TensorBatchOutput {
            descriptor: args[0].descriptor.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(std::slice::from_mut(v)),
        })
        .collect::<Vec<_>>();
    session
        .execute(&graph, &args, &[], &mut outputs, 12)
        .unwrap();
    assert_eq!(data, [6., 6.]);
    assert_eq!(
        session.device().events,
        [
            Upload(vec![3.]),
            Ran(a),
            Ran(c),
            Download(vec![6.]),
            Download(vec![6.])
        ]
    );
}

#[test]
fn pressure_prices_spills_and_reloads_before_submission() {
    use tensor_engine_core::memory;
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let y = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let b = g.binary(Add, y, y).unwrap();
    let c = g.binary(Add, b, b).unwrap();
    let d = g.binary(Add, a, a).unwrap();
    let sum = g.binary(Add, c, d).unwrap();
    let graph = g.finish([sum]).unwrap();
    let inputs = [batch(&[1.], 1, false), batch(&[3.], 1, false)];
    let desc = inputs[0].descriptor.clone();
    let resolved = graph.resolve(&[desc.clone(), desc.clone()]).unwrap();
    let mut device = Mock::default();
    let mut session = DeviceSession::new(&mut device);
    let mut data = [0f32];
    // An independent two-op chain costs 12 on device vs 16 on CPU.
    // Keeping both chains on device at 8 bytes adds a 10 ns round trip.
    for (cpu, budget, ops, spill, reload) in [(100, 8, 4, 8, 4), (8, 8, 3, 4, 0), (8, 12, 5, 0, 0)]
    {
        let mut costs = CostModel::default();
        costs.operation(Operation::Add, (1, 1, 1), cpu, 1);
        costs.upload(4, 5);
        costs.download(4, 5);
        session.set_cost_model(Some(costs.into()));
        let mut outputs = [TensorBatchOutput {
            descriptor: desc.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut data),
        }];
        let before = session.device().queued;
        memory::reset_peaks();
        session
            .execute(&resolved, &inputs, &[], &mut outputs, budget)
            .unwrap();
        assert_eq!(data, [16.]);
        let stats = session.resources();
        // The plan simulates placements, which use no memory.
        assert_eq!(memory::peak(memory::Space::Device), stats.peak_bytes);
        assert_eq!(stats.peak_bytes, budget);
        assert_eq!(stats.spill_bytes, spill);
        assert_eq!(stats.reload_bytes, reload);
        assert_eq!(session.device().queued - before, ops);
    }
}

#[test]
fn models_share_one_budget_and_validate_weights() {
    use tensor_engine_runtime::{EvictionPolicy, ModelCache};
    let mut g = GraphBuilder::new();
    let w = input(&mut g, Cardinality::Shared);
    let x = input(&mut g, Cardinality::PerRow);
    let y = g.binary(Add, x, w).unwrap();
    let graph = g.finish([y]).unwrap();
    let desc = TensorDescriptor::new(DType::Float32, [1]);
    let resolved = graph.resolve(&[desc.clone(), desc.clone()]).unwrap();
    for (policy, hits, evictions) in [
        (EvictionPolicy::Lru, 1, 2),
        (EvictionPolicy::SecondChance, 2, 1),
        (EvictionPolicy::WeightFrequency, 2, 1),
    ] {
        let mut pool = ModelCache::new(16, policy);
        let mut device = Mock::default();
        let call = |pool: &mut ModelCache<Allocation>, device: &mut Mock, id: u64, key: u8| {
            let weight = [key as f32];
            let inputs = [batch(&weight, 1, true), batch(&[1.], 1, false)];
            let mut out = [0.];
            let matched = pool
                .with_session(device, id, 12, |session, available| {
                    assert!(available >= 12);
                    session.execute(
                        &resolved,
                        &inputs,
                        &[Some([key; 16]), None],
                        &mut [TensorBatchOutput {
                            descriptor: desc.clone(),
                            rows: 1,
                            data: MutableBufferView::from_slice(&mut out),
                        }],
                        usize::MAX,
                    )?;
                    Ok(session.resources().matched_weight_bytes)
                })
                .unwrap();
            assert_eq!(out, [weight[0] + 1.]);
            assert_eq!(pool.bytes(), device.live.get());
            assert!(device.peak <= 16);
            matched
        };
        let matched: usize = [0, 0, 1, 2, 0]
            .into_iter()
            .map(|id| call(&mut pool, &mut device, id, 1))
            .sum();
        assert_eq!(matched, hits * 4);
        assert_eq!(pool.evictions(), evictions);
        assert_eq!(call(&mut pool, &mut device, 0, 2), 0);
        assert_eq!(call(&mut pool, &mut device, 0, 2), 4);
        pool.set_budget(4);
        assert_eq!(device.live.get(), 4);
        pool.release(0);
        assert_eq!(device.live.get(), 0);
        pool.set_budget(16);
        call(&mut pool, &mut device, 1, 1);
        call(&mut pool, &mut device, 2, 1);
        let error = pool.with_session(&mut device, 1, 12, |_, _| {
            Err::<(), _>(TensorError::new(ErrorCode::Internal, "fail"))
        });
        assert!(error.is_err());
        assert_eq!(device.live.get(), 4);
        pool.set_budget(0);
        assert_eq!(device.live.get(), 0);
    }
}

#[test]
fn weight_eviction_prices_only_useful_bytes_and_reloads_missing_slots() {
    use std::sync::Arc;
    use tensor_engine_runtime::{CostModel, EvictionPolicy, ModelCache};
    let mut g = GraphBuilder::new();
    let a = input(&mut g, Cardinality::Shared);
    let b = input(&mut g, Cardinality::Shared);
    let x = input(&mut g, Cardinality::PerRow);
    let y = input(&mut g, Cardinality::PerRow);
    let ax = g.binary(Add, x, a).unwrap();
    let by = g.binary(Add, y, b).unwrap();
    let graph = g.finish([ax, by]).unwrap();
    let inputs = [
        batch(&[1.], 1, true),
        batch(&[2., 3.], 1, true),
        batch(&[4.], 1, false),
        batch(&[5., 6.], 1, false),
    ];
    let resolved = graph
        .resolve(&inputs.clone().map(|i| i.descriptor))
        .unwrap();
    for (small_ns, large_ns, kept) in [(10, Some(15), 8), (20, Some(15), 4), (20, None, 8)] {
        let mut device = Mock::default();
        let mut costs = CostModel::default();
        costs.upload(4, small_ns);
        if let Some(ns) = large_ns {
            costs.upload(8, ns);
        }
        let mut pool = ModelCache::new(64, EvictionPolicy::WeightCost);
        pool.set_reload_costs(Some(Arc::new(costs)));
        for expected in [0, kept] {
            let mut left = [0f32];
            let mut right = [0f32; 2];
            pool.with_session(&mut device, 7, 64, |s, limit| {
                assert_eq!(s.cached_bytes(), expected);
                s.execute(
                    &resolved,
                    &inputs,
                    &[Some([1; 16]), Some([2; 16]), None, None],
                    &mut [
                        TensorBatchOutput {
                            descriptor: inputs[2].descriptor.clone(),
                            rows: 1,
                            data: MutableBufferView::from_slice(&mut left),
                        },
                        TensorBatchOutput {
                            descriptor: inputs[3].descriptor.clone(),
                            rows: 1,
                            data: MutableBufferView::from_slice(&mut right),
                        },
                    ],
                    limit,
                )?;
                assert_eq!(s.resources().matched_weight_bytes, expected);
                Ok(())
            })
            .unwrap();
            assert_eq!(left, [5.]);
            assert_eq!(right, [7., 9.]);
            assert_eq!(pool.bytes(), 12);
            pool.set_budget(8);
            assert_eq!(pool.bytes(), kept);
            assert_eq!(device.live.get(), kept);
            assert_eq!(pool.evictions(), 0);
            pool.set_budget(64);
        }
        pool.set_budget(1);
        assert_eq!(device.live.get(), 0);
        assert_eq!(pool.evictions(), 1);
    }
}

#[test]
fn frequency_is_per_weight_and_expires_after_four_calls() {
    use tensor_engine_runtime::{EvictionPolicy, ModelCache};
    let mut g = GraphBuilder::new();
    let a = input(&mut g, Cardinality::Shared);
    let b = input(&mut g, Cardinality::Shared);
    let x = input(&mut g, Cardinality::PerRow);
    let y = g.binary(Add, x, a).unwrap();
    let z = g.binary(Add, y, b).unwrap();
    let graph = g.finish([z]).unwrap();
    let desc = TensorDescriptor::new(DType::Float32, [1]);
    let resolved = graph.resolve(&vec![desc.clone(); 3]).unwrap();
    for idle in [0, 2, 3, 4] {
        let mut device = Mock::default();
        let mut pool = ModelCache::new(32, EvictionPolicy::WeightFrequency);
        for revision in [1, 2] {
            let right = [revision as f32];
            let inputs = [
                batch(&[10.], 1, true),
                batch(&right, 1, true),
                batch(&[1.], 1, false),
            ];
            let mut out = [0f32];
            pool.with_session(&mut device, 1, 32, |s, budget| {
                s.execute(
                    &resolved,
                    &inputs,
                    &[Some([0; 16]), Some([revision; 16]), None],
                    &mut [TensorBatchOutput {
                        descriptor: desc.clone(),
                        rows: 1,
                        data: MutableBufferView::from_slice(&mut out),
                    }],
                    budget,
                )
            })
            .unwrap();
            assert_eq!(out, [11. + revision as f32]);
        }
        for _ in 0..idle {
            pool.with_session(&mut device, 2, 0, |_, _| Ok(())).unwrap();
        }
        pool.set_budget(4);
        assert_eq!(device.live.get(), 4);
        pool.with_session(&mut device, 1, 4, |s, _| {
            // Slot 0 has two uses until the first expires, then loses the slot tie.
            assert_eq!(s.cached_input(0).is_some(), idle < 3);
            assert_eq!(s.cached_input(1).is_some(), idle >= 3);
            Ok(())
        })
        .unwrap();
    }
}

struct TwicePlusBias(ValueId, ValueId, ValueId);
impl tensor_engine_runtime::Fusion<Mock> for TwicePlusBias {
    fn select(
        &self,
        _: &tensor_engine_ir::ResolvedGraph<'_>,
        id: ValueId,
    ) -> Option<tensor_engine_runtime::Replacement> {
        (id == self.2).then(|| tensor_engine_runtime::Replacement {
            name: "twice_plus_bias",
            inputs: vec![self.0, self.1],
        })
    }
    fn compute(
        &self,
        d: &mut Mock,
        _: &DeviceOp<'_>,
        b: &[&Allocation],
    ) -> Result<Allocation, TensorError> {
        Ok(d.allocate(vec![2. * b[0].values[0] + b[1].values[0]], 0))
    }
}

#[test]
fn joint_residency_changes_the_optimum_and_refreshes_on_reuse() {
    use tensor_engine_runtime::{CostModel, DeviceSession, JointCosts, JointSearch};
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let b = input(&mut g, Cardinality::Shared);
    let twice = g.binary(Add, x, x).unwrap();
    let y = g.binary(Add, twice, b).unwrap();
    let graph = g.finish([y]).unwrap();
    let inputs = [batch(&[2.], 1, false), batch(&[3.], 1, true)];
    let changed = [batch(&[2.], 1, false), batch(&[5.], 1, true)];
    let resolved = graph
        .resolve(&inputs.clone().map(|v| v.descriptor))
        .unwrap();
    let mut transfers = CostModel::default();
    transfers.upload(4, 10);
    transfers.download(4, 5);
    let keys = [None, Some([7; 16])];
    let other = [None, Some([8; 16])];
    let mut costs = JointCosts::new(&resolved, 1);
    costs.record(twice, 11, Some(100), None);
    let model = std::sync::Arc::new(transfers);
    for mode in [JointSearch::Bounded, JointSearch::Exhaustive] {
        let mut device = Mock::default();
        let mut s = DeviceSession::new(&mut device);
        s.set_fusion(TwicePlusBias(x, b, y));
        s.set_cost_model(Some(model.clone()));
        for cpu in [30, 11] {
            costs.record(y, cpu, Some(100), Some(("twice_plus_bias", 2)));
            let mut plan = s
                .prepare_joint_keyed(&resolved, &inputs, &keys, 1, 12, &costs, mode)
                .unwrap()
                .unwrap();
            // First pass prefers the fused kernel even when cold, and
            // leaves key 7 resident. Second pass needs a hit to beat CPU.
            for (args, key, hit, expected) in [
                (&inputs, &keys, cpu == 11, 7.),
                (&inputs, &keys, true, 7.),
                (&changed, &other, false, 9.),
                (&inputs, &keys, false, 7.),
            ] {
                let mut data = [0.0f32];
                plan.execute(
                    args,
                    key,
                    &mut [TensorBatchOutput {
                        descriptor: inputs[0].descriptor.clone(),
                        rows: 1,
                        data: MutableBufferView::from_slice(&mut data),
                    }],
                )
                .unwrap();
                let r = plan.resources();
                let stats = plan.joint_stats().unwrap();
                let gpu = cpu == 30 || hit;
                assert!(stats.complete);
                assert_eq!(data, [expected]);
                assert_eq!(stats.fused, usize::from(gpu));
                assert_eq!(
                    stats.estimated_ns,
                    if hit {
                        17
                    } else if gpu {
                        27
                    } else {
                        22
                    }
                );
                assert_eq!(r.matched_weight_bytes, if hit { 4 } else { 0 });
                assert_eq!(
                    r.uploaded_bytes,
                    if hit {
                        4
                    } else if gpu {
                        8
                    } else {
                        0
                    }
                );
                assert_eq!(r.downloaded_bytes, if gpu { 4 } else { 0 });
                assert_eq!(r.peak_bytes, if gpu { 12 } else { 0 });
            }
        }
    }
}

#[test]
fn joint_search_charges_for_eviction_and_reload_of_a_live_weight() {
    use tensor_engine_runtime::{CostModel, DeviceSession, JointCosts, JointSearch};
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let b = input(&mut g, Cardinality::Shared);
    let c = input(&mut g, Cardinality::Shared);
    let twice = g.binary(Add, x, x).unwrap();
    let y = g.binary(Add, twice, b).unwrap();
    let t = g.binary(Add, y, c).unwrap();
    let u = g.binary(Add, t, b).unwrap();
    let graph = g.finish([u]).unwrap();
    let inputs = [
        batch(&[2.], 1, false),
        batch(&[3.], 1, true),
        batch(&[5.], 1, true),
    ];
    let resolved = graph
        .resolve(&inputs.clone().map(|v| v.descriptor))
        .unwrap();
    let keys = [None, Some([7; 16]), Some([8; 16])];
    let mut costs = JointCosts::new(&resolved, 1);
    for id in [twice, t, u] {
        costs.record(id, 1000, Some(30), None);
    }
    costs.record(y, 1000, Some(30), Some(("twice_plus_bias", 2)));
    for mode in [JointSearch::Bounded, JointSearch::Exhaustive] {
        let mut transfers = CostModel::default();
        transfers.upload(4, 10);
        transfers.download(4, 5);
        let mut device = Mock::default();
        let mut s = DeviceSession::new(&mut device);
        s.set_fusion(TwicePlusBias(x, b, y));
        s.set_cost_model(Some(std::sync::Arc::new(transfers)));
        for budget in [12, 16] {
            s.clear();
            let mut plan = s
                .prepare_joint_keyed(&resolved, &inputs, &keys, 1, budget, &costs, mode)
                .unwrap()
                .unwrap();
            for warm in [false, true] {
                let mut data = [0.0f32];
                plan.execute(
                    &inputs,
                    &keys,
                    &mut [TensorBatchOutput {
                        descriptor: inputs[0].descriptor.clone(),
                        rows: 1,
                        data: MutableBufferView::from_slice(&mut data),
                    }],
                )
                .unwrap();
                assert_eq!(data, [15.]);
                let r = plan.resources();
                let stats = plan.joint_stats().unwrap();
                assert!(stats.complete);
                assert_eq!((stats.fused, stats.gpu), (1, 3));
                // With just three words the middle operation evicts b.
                // The final operation must evict c to reload b.
                let (hits, uploads, evictions, reload) = match (budget, warm) {
                    (12, false) => (0, 16, 2, 4),
                    (12, true) => (4, 12, 2, 4),
                    (_, false) => (0, 12, 0, 0),
                    (_, true) => (8, 4, 0, 0),
                };
                assert_eq!(
                    (
                        r.matched_weight_bytes,
                        r.uploaded_bytes,
                        r.evictions,
                        r.reload_bytes
                    ),
                    (hits, uploads, evictions, reload)
                );
                assert_eq!(stats.estimated_ns, 62 + 10 * (uploads / 4) as u128 + 5);
                assert_eq!(r.peak_bytes, budget);
            }
        }
    }
}

#[test]
fn calibrated_fusion_prices_transfers_cache_and_budget() {
    use std::sync::Arc;
    use tensor_engine_runtime::{CostModel, DeviceSession, FusionChoice::*, FusionCosts};
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let b = input(&mut g, Cardinality::Shared);
    let twice = g.binary(Add, x, x).unwrap();
    let y = g.binary(Add, twice, b).unwrap();
    let graph = g.finish([y]).unwrap();
    let inputs = [batch(&[2.], 1, false), batch(&[3.], 1, true)];
    let types = inputs.clone().map(|v| v.descriptor);
    let resolved = graph.resolve(&types).unwrap();
    let mut device = Mock::default();
    let mut s = DeviceSession::new(&mut device);
    s.set_fusion(TwicePlusBias(x, b, y));
    s.set_profiling(true);
    let mut model = CostModel::default();
    let costs = FusionCosts {
        cpu_ns: 28,
        separate_ns: 6,
        fused_ns: 5,
        separate_peak: 16,
        fused_peak: 12,
    };
    model.upload(4, 10);
    model.fusion(&resolved, 1, costs);
    let mut run = |model: &Arc<CostModel>, key: u8, budget, expected| {
        s.set_cost_model(Some(model.clone()));
        let mut data = [0f32];
        s.execute(
            &resolved,
            &inputs,
            &[None, Some([key; 16])],
            &mut [TensorBatchOutput {
                descriptor: types[0].clone(),
                rows: 1,
                data: MutableBufferView::from_slice(&mut data),
            }],
            budget,
        )
        .unwrap();
        assert_eq!(data, [7.]);
        assert_eq!(s.fusion_choice(), expected);
        assert_eq!(
            s.profile().iter().any(|p| p.fused.is_some()),
            matches!(expected, None | Some(Fused))
        );
        s.set_cost_model(None);
    };
    let model = Arc::new(model);
    run(&model, 1, 16, None); // Missing D2H measurement falls back and primes the weight.
    let mut model = Arc::try_unwrap(model).ok().unwrap();
    model.download(4, 10);
    let model = Arc::new(model);
    run(&model, 1, 16, Some(Fused));
    run(&model, 2, 16, Some(Cpu)); // An additional upload makes CPU cheaper.
    let mut model = Arc::try_unwrap(model).ok().unwrap();
    model.fusion(
        &resolved,
        1,
        FusionCosts {
            cpu_ns: 100,
            separate_ns: 4,
            ..costs
        },
    );
    let model = Arc::new(model);
    run(&model, 2, 16, Some(Separate));
    run(&model, 2, 12, Some(Fused));
    run(&model, 2, 11, Some(Cpu));
    let mut model = Arc::try_unwrap(model).ok().unwrap();
    model.fusion_trials(&resolved, 1, costs, false, &[(100, 96); 20]);
    let model = Arc::new(model);
    run(&model, 2, 16, Some(Separate)); // Median alone would pick fused.
    run(&model, 2, 12, Some(Fused)); // Capacity overrides the preference.
    let mut model = Arc::try_unwrap(model).ok().unwrap();
    model.placement_trials(&resolved, 1, costs, false, &[[100, 90, 94]; 20]);
    let model = Arc::new(model);
    run(&model, 2, 16, Some(Separate)); // Warm calls already include x and the download.
    run(&model, 2, 12, Some(Fused)); // Only the fused plan fits.
    run(&model, 4, 16, Some(Cpu)); // 10 ns to reload a changed weight erases the gain.
    let mut model = Arc::try_unwrap(model).ok().unwrap();
    model.placement_trials(&resolved, 1, costs, false, &[[100, 70, 50]; 20]);
    let model = Arc::new(model);
    run(&model, 2, 16, Some(Fused)); // Still wins after reloading.
    s.set_profiling(false);
    s.set_cost_model(Some(model));
    for (key, kept) in [(2, 4), (3, 0)] {
        let mut data = [0f32];
        s.execute(
            &resolved,
            &inputs,
            &[None, Some([key; 16])],
            &mut [TensorBatchOutput {
                descriptor: types[0].clone(),
                rows: 1,
                data: MutableBufferView::from_slice(&mut data),
            }],
            11,
        )
        .unwrap();
        assert_eq!(s.fusion_choice(), Some(Cpu));
        assert_eq!(data, [7.]);
        assert_eq!(s.resources().matched_weight_bytes, kept);
        assert_eq!(s.resources().peak_bytes, kept);
        assert_eq!(s.cached_bytes(), kept);
    }
}

#[test]
fn region_prices_preserve_shared_values_and_exported_roots() {
    use std::sync::Arc;
    use tensor_engine_runtime::{CostModel, DeviceSession, Fusion, Replacement};
    struct Branches {
        x: ValueId,
        z: ValueId,
        left: ValueId,
        right: ValueId,
        total: ValueId,
    }
    impl Fusion<Mock> for Branches {
        fn select(
            &self,
            _: &tensor_engine_ir::ResolvedGraph<'_>,
            id: ValueId,
        ) -> Option<Replacement> {
            let (name, input) = if id == self.left {
                ("left", self.z)
            } else if id == self.right {
                ("right", self.z)
            } else if id == self.total {
                ("both", self.x)
            } else {
                return None;
            };
            Some(Replacement {
                name,
                inputs: vec![input],
            })
        }
        fn compute(
            &self,
            d: &mut Mock,
            op: &DeviceOp<'_>,
            inputs: &[&Allocation],
        ) -> Result<Allocation, TensorError> {
            let scale = if op.id == self.left {
                3.
            } else if op.id == self.right {
                4.
            } else {
                14.
            };
            Ok(d.allocate(inputs[0].values.iter().map(|v| v * scale).collect(), 0))
        }
    }
    let mut builder = GraphBuilder::new();
    let x = input(&mut builder, Cardinality::PerRow);
    let z = builder.binary(Add, x, x).unwrap();
    let a = builder.binary(Add, z, z).unwrap();
    let left = builder.binary(Add, a, z).unwrap();
    let b = builder.binary(Add, z, z).unwrap();
    let right = builder.binary(Add, b, b).unwrap();
    let total = builder.binary(Add, left, right).unwrap();
    let graph = builder.finish([total, z, left]).unwrap();
    let mut model = CostModel::default();
    let ty = batch(&[1.], 1, false).descriptor;
    let resolved = graph.resolve(std::slice::from_ref(&ty)).unwrap();
    assert_eq!(model.region_trials(&resolved, 1, x, true, &[]), None);
    assert_eq!(
        model.region_trials(&resolved, 1, left, false, &[(100, 70); 20]),
        Some(true)
    );
    assert_eq!(
        model.region_trials(&resolved, 1, right, true, &[(60, 100); 20]),
        Some(false)
    );
    let mut d = Mock::default();
    let mut s = DeviceSession::new(&mut d);
    s.set_fusion(Branches {
        x,
        z,
        left,
        right,
        total,
    });
    s.set_cost_model(Some(Arc::new(model)));
    s.set_profiling(true);
    for (width, budget, expected) in [
        (1, 128, vec!["left"]),
        (2, 128, vec!["left", "both"]),
        (1, 7, vec![]),
    ] {
        let values = vec![2.; width];
        let inputs = [batch(&values, 1, false)];
        let graph = graph.resolve(&[inputs[0].descriptor.clone()]).unwrap();
        let mut results = [vec![0f32; width], vec![0f32; width], vec![0f32; width]];
        let mut outputs = results
            .iter_mut()
            .map(|data| TensorBatchOutput {
                descriptor: inputs[0].descriptor.clone(),
                rows: 1,
                data: MutableBufferView::from_slice(data),
            })
            .collect::<Vec<_>>();
        s.execute(&graph, &inputs, &[], &mut outputs, budget)
            .unwrap();
        assert_eq!(
            results,
            [vec![28.; width], vec![4.; width], vec![12.; width]]
        );
        assert_eq!(
            s.profile()
                .iter()
                .filter_map(|op| op.fused)
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(s.profile().iter().filter(|op| op.id == z).count(), 1);
        assert!(s.resources().peak_bytes <= budget);
    }
    // Both projections may be fused, but total has only a CPU price.
    // Its exported inputs must be downloaded once even with multiple readers.
    use tensor_engine_runtime::{JointCosts, JointSearch};
    let inputs = [batch(&[2.], 1, false)];
    let mut costs = JointCosts::new(&resolved, 1);
    assert!(
        s.prepare_joint(&resolved, &inputs, 1, 128, &costs, JointSearch::Bounded)
            .unwrap()
            .is_none()
    );
    costs.record(z, 100, Some(2), None);
    costs.record(a, 100, Some(2), None);
    costs.record(b, 100, Some(2), None);
    costs.record(left, 100, Some(2), Some(("left", 1)));
    costs.record(right, 100, Some(2), Some(("right", 1)));
    costs.record(total, 3, None, None);
    // No transfer samples on the previous model.
    assert!(
        s.prepare_joint(&resolved, &inputs, 1, 128, &costs, JointSearch::Bounded)
            .unwrap()
            .is_none()
    );
    let mut transfers = CostModel::default();
    transfers.upload(4, 4);
    transfers.download(4, 5);
    s.set_cost_model(Some(Arc::new(transfers)));
    for budget in [7, 8, 12, 128] {
        let mut optimum = None;
        for mode in [JointSearch::Exhaustive, JointSearch::Bounded] {
            let mut prepared = s
                .prepare_joint(&resolved, &inputs, 1, budget, &costs, mode)
                .unwrap()
                .unwrap();
            let t = prepared.joint_stats().unwrap();
            assert!(t.complete);
            assert_eq!(*optimum.get_or_insert(t.estimated_ns), t.estimated_ns);
            let mut values = [[0f32]; 3];
            let mut out = values
                .iter_mut()
                .map(|data| TensorBatchOutput {
                    descriptor: ty.clone(),
                    rows: 1,
                    data: MutableBufferView::from_slice(data),
                })
                .collect::<Vec<_>>();
            assert!(
                prepared
                    .execute(&inputs, &[Some([1; 16])], &mut out)
                    .is_err()
            );
            prepared.execute(&inputs, &[], &mut out).unwrap();
            assert_eq!(values, [[28.], [4.], [12.]]);
            let r = prepared.resources();
            assert!(r.peak_bytes <= budget);
            let compute: u128 = prepared
                .profile()
                .iter()
                .map(|p| match (p.fused, p.on_device, p.id == total) {
                    (Some(_), true, _) => 1,
                    (_, true, false) => 2,
                    (_, false, true) => 3,
                    (_, false, false) => 100,
                    _ => panic!("CPU-only consumer on GPU"),
                })
                .sum();
            assert_eq!(
                t.estimated_ns,
                compute + r.uploaded_bytes as u128 + (r.downloaded_bytes / 4 * 5) as u128
            );
            if budget == 128 {
                assert_eq!((t.cpu, t.gpu, t.fused, t.estimated_ns), (1, 3, 2, 26));
            } else if budget == 7 {
                assert_eq!((t.cpu, t.gpu, t.fused), (6, 0, 0));
            }
        }
    }
}

#[test]
fn automatic_regions_reuse_selection_and_revalidate_each_batch() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Fusion, Replacement};
    struct Triples {
        roots: [ValueId; 2],
        shared: ValueId,
        selections: Rc<Cell<usize>>,
    }
    impl Fusion<Mock> for Triples {
        fn select(
            &self,
            _: &tensor_engine_ir::ResolvedGraph<'_>,
            id: ValueId,
        ) -> Option<Replacement> {
            self.selections.set(self.selections.get() + 1);
            self.roots.contains(&id).then(|| Replacement {
                name: "triple",
                inputs: vec![self.shared],
            })
        }
        fn compute(
            &self,
            d: &mut Mock,
            _: &DeviceOp<'_>,
            inputs: &[&Allocation],
        ) -> Result<Allocation, TensorError> {
            Ok(d.allocate(inputs[0].values.iter().map(|v| v * 3.).collect(), 0))
        }
    }
    let mut builder = GraphBuilder::new();
    let x = input(&mut builder, Cardinality::PerRow);
    let b = input(&mut builder, Cardinality::Shared);
    let z = builder.binary(Add, x, b).unwrap();
    let roots = std::array::from_fn(|_| {
        let t = builder.binary(Add, z, z).unwrap();
        builder.binary(Add, z, t).unwrap()
    });
    let graph = builder.finish(roots).unwrap();
    let inputs = [batch(&[1.], 1, false), batch(&[2.], 1, true)];
    let ty = inputs[0].descriptor.clone();
    let g = graph.resolve(&[ty.clone(), ty.clone()]).unwrap();
    let mut device = Mock::default();
    let mut session = DeviceSession::new(&mut device);
    let selections = Rc::new(Cell::new(0));
    session.set_fusion(Triples {
        roots,
        shared: z,
        selections: selections.clone(),
    });
    assert!(
        session
            .fusion_candidates(&g, &inputs, 1, 7)
            .unwrap()
            .is_empty()
    );
    assert!(
        session
            .prepare_regions(&g, &inputs, 1, 128)
            .unwrap()
            .is_none()
    );
    let mut model = CostModel::default();
    let candidates = session.fusion_candidates(&g, &inputs, 1, 128).unwrap();
    assert_eq!(candidates.iter().map(|c| c.root).collect::<Vec<_>>(), roots);
    for (i, c) in candidates.iter().enumerate() {
        assert!(c.default_fused);
        let pair = if i == 0 { (90, 30) } else { (30, 90) };
        model
            .region_trials(&g, 1, c.root, c.default_fused, &[pair; 20])
            .unwrap();
    }
    session.set_cost_model(Some(std::sync::Arc::new(model)));
    session.set_profiling(true);
    session.set_host_inputs([0]);
    assert!(
        session
            .prepare_regions(&g, &inputs, 1, 128)
            .unwrap()
            .is_none()
    );
    session.set_host_inputs([]);
    let mut plan = session
        .prepare_regions(&g, &inputs, 1, 128)
        .unwrap()
        .unwrap();
    let before = selections.get();
    for (x, b, key, matched) in [(1., 2., 1, 0), (3., 2., 1, 4), (5., 4., 2, 0)] {
        let values = [x];
        let bias = [b];
        let inputs = [batch(&values, 1, false), batch(&bias, 1, true)];
        let mut results = [[0f32]; 2];
        let mut outputs = results.each_mut().map(|v| TensorBatchOutput {
            descriptor: ty.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(v),
        });
        plan.execute(&inputs, &[None, Some([key; 16])], &mut outputs)
            .unwrap();
        assert_eq!(results, [[3. * (x + b)]; 2]);
        assert_eq!(plan.resources().matched_weight_bytes, matched);
        assert_eq!(
            plan.profile()
                .iter()
                .filter(|p| p.fused.is_some())
                .map(|p| p.id)
                .collect::<Vec<_>>(),
            [roots[0]]
        );
        assert_eq!(selections.get(), before);
    }
    let mut values = [[0f32; 2]; 2];
    let mut out = values.each_mut().map(|v| TensorBatchOutput {
        descriptor: ty.clone(),
        rows: 2,
        data: MutableBufferView::from_slice(v),
    });
    assert!(plan.execute(&inputs, &[], &mut out).is_err());
    assert!(plan.profile().is_empty());
    assert_eq!(plan.resources().peak_bytes, 0);
    let mut values = [[0f32]; 2];
    let mut out = values.each_mut().map(|v| TensorBatchOutput {
        descriptor: ty.clone(),
        rows: 1,
        data: MutableBufferView::from_slice(v),
    });
    let mut invalid = inputs.clone();
    invalid[0].is_constant = true;
    assert!(plan.execute(&invalid, &[], &mut out).is_err());
    plan.execute(&inputs, &[], &mut out).unwrap();
    assert_eq!(values, [[9.]; 2]);
}

#[test]
fn overlap_submits_independent_work_before_blocking_on_a_device_result() {
    use tensor_engine_runtime::DeviceSession;
    let mut builder = GraphBuilder::new();
    let x = input(&mut builder, Cardinality::PerRow);
    let y = input(&mut builder, Cardinality::PerRow);
    let a = builder.binary(Add, x, x).unwrap();
    let view = builder.reshape(a, [Dim::Fixed(1)]).unwrap();
    let cpu = builder.unary(Sqrt, view).unwrap();
    let b = builder.binary(Add, y, y).unwrap();
    let sum = builder.binary(Add, cpu, b).unwrap();
    let graph = builder.finish([sum, view]).unwrap();
    let args = [batch(&[8.], 1, false), batch(&[3.], 1, false)];
    let d = args[0].descriptor.clone();
    let resolved = graph.resolve(&[d.clone(), d.clone()]).unwrap();
    for (overlap, profiling, budget, reordered) in [
        (true, false, 64, true),
        (false, false, 64, false),
        (true, true, 64, false),
        (true, false, 16, true),
        (true, false, 8, false),
    ] {
        let mut mock = Mock::default();
        let mut session = DeviceSession::new(&mut mock);
        session.set_branch_overlap(overlap);
        session.set_prefetch_limit(4);
        session.set_profiling(profiling);
        let mut result = [[0f32]; 2];
        let mut outputs = result.each_mut().map(|data| TensorBatchOutput {
            descriptor: d.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(data),
        });
        session
            .execute(&resolved, &args, &[], &mut outputs, budget)
            .unwrap();
        assert_eq!(result, [[10.], [16.]]);
        assert!(session.resources().peak_bytes <= budget);
        let events = &session.device().events;
        let submitted = events.iter().position(|e| e == &Ran(b)).unwrap();
        let waited = events
            .iter()
            .position(|e| e == &Download(vec![16.]))
            .unwrap();
        assert_eq!(submitted < waited, reordered);
        let expected = if reordered { 4 } else { 0 };
        assert_eq!(session.resources().prefetched_bytes, expected);
        if reordered {
            let [(at, values)] = session.device().prefetched.as_slice() else {
                panic!("one backing allocation expected")
            };
            assert!(*at <= submitted);
            assert_eq!(values, &[16.]);
        }
        assert_eq!(
            events.iter().filter(|e| e == &&Download(vec![16.])).count(),
            1
        );
        assert_eq!(session.device().live.get(), 0);
    }
}

#[test]
fn overlap_keeps_a_shared_reader_alive_when_last_use_moves_earlier() {
    use tensor_engine_runtime::DeviceSession;
    let mut builder = GraphBuilder::new();
    let x = input(&mut builder, Cardinality::PerRow);
    let a = builder.binary(Add, x, x).unwrap();
    let cpu = builder.unary(Sqrt, a).unwrap();
    let b = builder.binary(Add, a, a).unwrap();
    let sum = builder.binary(Add, cpu, b).unwrap();
    let graph = builder.finish([sum]).unwrap();
    let args = [batch(&[8.], 1, false)];
    let d = args[0].descriptor.clone();
    let resolved = graph.resolve(std::slice::from_ref(&d)).unwrap();
    for fail in [None, Some("download")] {
        let mut mock = Mock {
            fail,
            ..Default::default()
        };
        let mut session = DeviceSession::new(&mut mock);
        session.set_branch_overlap(true);
        let mut result = [0f32];
        let out = TensorBatchOutput {
            descriptor: d.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut result),
        };
        let status = session.execute(&resolved, &args, &[], &mut [out], 64);
        if fail.is_some() {
            assert!(status.is_err());
        } else {
            status.unwrap();
            assert_eq!(result, [36.]);
        }
        assert_eq!(
            &session.device().events[..4],
            &[Upload(vec![8.]), Ran(a), Ran(b), Download(vec![16.])]
        );
        assert_eq!(session.device().drains, 1);
        assert_eq!(session.device().live.get(), 0);
    }
}

#[test]
fn overlap_preserves_calibrated_cpu_and_device_placements() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};
    let mut builder = GraphBuilder::new();
    let x = input(&mut builder, Cardinality::PerRow);
    let y = input(&mut builder, Cardinality::PerRow);
    // Both widths have device kernels. Only the wider Add justifies
    // transferring its input and result under the supplied calibration.
    let small = builder.binary(Add, x, x).unwrap();
    let large = builder.binary(Add, y, y).unwrap();
    let graph = builder.finish([small, large]).unwrap();
    let args = [batch(&[2.], 1, false), batch(&[3., 4.], 1, false)];
    let types = args.each_ref().map(|arg| arg.descriptor.clone());
    let resolved = graph.resolve(&types).unwrap();
    let mut prices = CostModel::default();
    prices.operation(Operation::Add, (1, 1, 1), 1, 100);
    prices.operation(Operation::Add, (1, 2, 2), 100, 1);
    for bytes in [4, 8] {
        prices.upload(bytes, 1);
        prices.download(bytes, 1);
    }
    let mut mock = Mock::default();
    let mut session = DeviceSession::new(&mut mock);
    session.set_cost_model(Some(prices.into()));
    session.set_branch_overlap(true);
    let mut x_out = [0f32];
    let mut y_out = [0f32; 2];
    let mut outputs = [
        TensorBatchOutput {
            descriptor: types[0].clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut x_out),
        },
        TensorBatchOutput {
            descriptor: types[1].clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut y_out),
        },
    ];
    session
        .execute(&resolved, &args, &[], &mut outputs, 64)
        .unwrap();
    assert_eq!(x_out, [4.]);
    assert_eq!(y_out, [6., 8.]);
    assert_eq!(
        session.device().events,
        [Upload(vec![3., 4.]), Ran(large), Download(vec![6., 8.])]
    );
}

#[test]
fn overlap_consumes_a_branch_before_spilling_an_export() {
    use tensor_engine_runtime::DeviceSession;
    let mut builder = GraphBuilder::new();
    let x = input(&mut builder, Cardinality::PerRow);
    let y = input(&mut builder, Cardinality::PerRow);
    let cpu = builder.unary(Sqrt, x).unwrap();
    let a = builder.binary(Add, x, x).unwrap();
    let b = builder.binary(Add, y, y).unwrap();
    let c = builder.binary(Add, a, a).unwrap();
    let d = builder.binary(Add, b, b).unwrap();
    let graph = builder.finish([cpu, c, d]).unwrap();
    let args = [batch(&[4.], 1, false), batch(&[3.], 1, false)];
    let desc = args[0].descriptor.clone();
    let resolved = graph.resolve(&[desc.clone(), desc.clone()]).unwrap();
    // In compact order x is still needed by the CPU. Its clean GPU copy
    // can be discarded without a download before spilling the export c.
    for (enabled, evictions, spill, reload) in [(false, 3, 12, 8), (true, 2, 4, 0)] {
        let mut mock = Mock {
            workspace: 4,
            ..Mock::default()
        };
        let mut session = DeviceSession::new(&mut mock);
        session.set_branch_overlap(enabled);
        let mut result = [[0f32]; 3];
        let mut outputs = result.each_mut().map(|data| TensorBatchOutput {
            descriptor: desc.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(data),
        });
        session
            .execute(&resolved, &args, &[], &mut outputs, 12)
            .unwrap();
        assert_eq!(result, [[2.], [16.], [12.]]);
        let stats = session.resources();
        assert_eq!(stats.peak_bytes, 12);
        assert_eq!(session.device().peak, 12);
        assert_eq!(stats.evictions, evictions);
        assert_eq!(stats.spill_bytes, spill);
        assert_eq!(stats.reload_bytes, reload);
        assert_eq!(session.device().live.get(), 0);
    }
}

#[test]
fn tiled_matmul_handles_tails_workspace_and_host_intermediates() {
    use tensor_engine_runtime::DeviceSession;
    let (m, k, n) = (7, 5, 11);
    let x: Vec<_> = (1..=m * k).map(|v| v as f32).collect();
    let w: Vec<_> = (1..=k * n).map(|v| v as f32).collect();
    let mut weight = batch(&w, m, true);
    weight.descriptor.shape = vec![k, n];
    let args = [batch(&x, m, false), weight];
    for expression in ["(matmul x w)", "(sqrt (matmul x w))"] {
        let graph: Graph =
            format!("(graph (per_row x Float32) (shared w Float32) (output {expression}))")
                .parse()
                .unwrap();
        let resolved = graph
            .resolve(&args.each_ref().map(|v| v.descriptor.clone()))
            .unwrap();
        let mut reference = vec![0f32; m * n];
        let desc = resolved.output_descriptors()[0].clone();
        execute(
            &resolved,
            &args,
            &mut [TensorBatchOutput {
                descriptor: desc.clone(),
                rows: m,
                data: MutableBufferView::from_slice(&mut reference),
            }],
        )
        .unwrap();
        // A single dot product needs 44 bytes and 3 bytes of workspace.
        for budget in [46, 47, 100, 161, 248, 450, 670] {
            let mut mock = Mock {
                matmul: true,
                workspace: 3,
                ..Mock::default()
            };
            let mut session = DeviceSession::new(&mut mock);
            session.set_profiling(true);
            session.set_matmul_tiling(true);
            let mut result = vec![f32::NAN; m * n];
            session
                .execute(
                    &resolved,
                    &args,
                    &[],
                    &mut [TensorBatchOutput {
                        descriptor: desc.clone(),
                        rows: m,
                        data: MutableBufferView::from_slice(&mut result),
                    }],
                    budget,
                )
                .unwrap();
            assert_eq!(result, reference);
            let s = session.resources();
            assert_eq!(session.device().peak, s.peak_bytes);
            assert!(s.peak_bytes <= budget);
            let op = &session.profile()[0];
            assert_eq!(op.on_device, budget >= 47);
            assert_eq!(op.downloaded, if budget >= 47 { 4 * m * n } else { 0 });
            assert_eq!(
                op.uploaded,
                session
                    .device()
                    .events
                    .iter()
                    .map(|e| if let Upload(v) = e { v.len() * 4 } else { 0 })
                    .sum::<usize>()
            );
            assert_eq!(session.device().live.get(), 0);
        }
    }
}

#[test]
fn tile_costs_choose_the_resident_operand_and_respect_cpu_cost() {
    use std::sync::Arc;
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};

    let graph: Graph = "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
        .parse()
        .unwrap();
    let (m, k, n) = (7, 5, 11);
    let x: Vec<_> = (1..=m * k).map(|v| v as f32).collect();
    let w: Vec<_> = (1..=k * n).map(|v| v as f32).collect();
    let mut weight = batch(&w, m, true);
    weight.descriptor.shape = vec![k, n];
    let args = [batch(&x, m, false), weight];
    let resolved = graph
        .resolve(&args.each_ref().map(|v| v.descriptor.clone()))
        .unwrap();
    let desc = resolved.output_descriptors()[0].clone();
    let mut reference = vec![0f32; m * n];
    execute(
        &resolved,
        &args,
        &mut [TensorBatchOutput {
            descriptor: desc.clone(),
            rows: m,
            data: MutableBufferView::from_slice(&mut reference),
        }],
    )
    .unwrap();
    // At 44 bytes only 1x1 fits. A turn reuses the final operand.
    for (cpu, force_host, budget, costly, expected) in [
        (100000, false, 44, 0, Some(1 + m * n)),
        (1, false, 44, 0, None),
        (100000, true, 44, 0, None),
        (1, false, 1000, 0, None),
        // Four row and four column strips, including both tails.
        (100000, false, 144, 40, Some(17)),
        (100000, false, 144, 60, Some(17)),
    ] {
        let mut costs = CostModel::default();
        costs.operation(Operation::MatMul, (m, k, n), cpu, 100);
        for size in [4, 4 * m * k, 4 * k * n, 4 * m * n] {
            costs.upload(size, 10);
            costs.download(size, 10);
        }
        if costly != 0 {
            for size in [20, 40, 60, 80, 100] {
                costs.upload(size, if size == costly { 20 } else { 10 });
            }
        }
        let mut mock = Mock {
            matmul: true,
            ..Mock::default()
        };
        let mut session = DeviceSession::new(&mut mock);
        session.set_profiling(true);
        session.set_matmul_tiling(true);
        session.set_cost_model(Some(Arc::new(costs)));
        if force_host {
            session.set_host_inputs([1]);
        }
        let mut result = vec![f32::NAN; m * n];
        session
            .execute(
                &resolved,
                &args,
                &[],
                &mut [TensorBatchOutput {
                    descriptor: desc.clone(),
                    rows: m,
                    data: MutableBufferView::from_slice(&mut result),
                }],
                budget,
            )
            .unwrap();
        assert_eq!(result, reference);
        assert_eq!(session.profile()[0].on_device, expected.is_some());
        let uploads: Vec<_> = session
            .device()
            .events
            .iter()
            .filter_map(|e| {
                if let Upload(v) = e {
                    Some(v.len())
                } else {
                    None
                }
            })
            .collect();
        if costly != 0 {
            // Reversing the relative price switches the operand retained
            // across the inner loop. The third upload is the cheaper strip.
            assert_eq!(uploads[2] * 4, 100 - costly);
        }
        if let Some(count) = expected {
            assert_eq!(uploads.len(), count);
        }
        assert_eq!(
            session.profile()[0].uploaded,
            4 * uploads.iter().sum::<usize>()
        );
        assert_eq!(session.resources().peak_bytes, session.device().peak);
        assert!(session.device().peak <= budget);
    }
}

#[test]
fn shared_rows_are_disjoint_and_charged_only_on_the_device_prefix() {
    use std::sync::Arc;
    use tensor_engine_runtime::{CostModel, DeviceSession, MatmulSharing, Operation};
    let (m, k, n) = (11, 7, 5);
    let x: Vec<_> = (1..=m * k).map(|v| v as f32).collect();
    let w: Vec<_> = (1..=k * n).map(|v| v as f32).collect();
    let mut weight = batch(&w, m, true);
    weight.descriptor.shape = vec![k, n];
    let args = [batch(&x, m, false), weight];
    let shape = (m, k, n);
    let budget = 300;
    for expr in ["(matmul x w)", "(sqrt (matmul x w))"] {
        let graph: Graph =
            format!("(graph (per_row x Float32) (shared w Float32) (output {expr}))")
                .parse()
                .unwrap();
        let resolved = graph
            .resolve(&args.each_ref().map(|v| v.descriptor.clone()))
            .unwrap();
        let desc = resolved.output_descriptors()[0].clone();
        let mut expected = vec![0f32; m * n];
        execute(
            &resolved,
            &args,
            &mut [TensorBatchOutput {
                descriptor: desc.clone(),
                rows: m,
                data: MutableBufferView::from_slice(&mut expected),
            }],
        )
        .unwrap();
        for (pipeline, trial, host_rows) in [
            (true, 0, 0),
            (false, 0, 4),
            (false, 12000, 0),
            (false, 500, 3),
        ] {
            let mut costs = CostModel::default();
            costs.operation(Operation::MatMul, (1, k, 1), 100, 10);
            costs.upload(4, 1);
            costs.download(4, 1);
            costs.matmul_worker((4, k, n), 500);
            costs.matmul_worker((5, k, n), 11000);
            costs.matmul_sharing(
                shape,
                budget,
                false,
                MatmulSharing {
                    cpu_ns: 20000,
                    device_ns: 10000,
                    worker_ns: 10,
                },
            );
            if trial > 0 {
                costs.matmul_sharing_trials(
                    shape,
                    budget,
                    false,
                    3,
                    &[200, trial, trial, trial, trial],
                );
                costs.matmul_sharing_trials(shape, budget, false, m, &[1]);
            }
            let mut mock = Mock {
                matmul: true,
                ..Mock::default()
            };
            let mut session = DeviceSession::new(&mut mock);
            session.set_matmul_tiling(true);
            session.set_tile_pipeline(pipeline);
            session.set_profiling(true);
            session.set_cost_model(Some(Arc::new(costs)));
            let mut result = vec![f32::NAN; m * n];
            session
                .execute(
                    &resolved,
                    &args,
                    &[],
                    &mut [TensorBatchOutput {
                        descriptor: desc.clone(),
                        rows: m,
                        data: MutableBufferView::from_slice(&mut result),
                    }],
                    budget,
                )
                .unwrap();
            assert_eq!(result, expected);
            let op = &session.profile()[0];
            assert_eq!(op.shared_cpu_rows, host_rows);
            assert_eq!(op.downloaded, (m - host_rows) * n * 4);
            assert_eq!(session.resources().peak_bytes, session.device().peak);
            assert!(session.device().peak <= budget);
            assert_eq!(session.device().live.get(), 0);
        }
    }
}

#[test]
fn matmul_worker_reuses_only_identical_keyed_weights() {
    use tensor_engine_runtime::{CostModel, DeviceSession, MatmulSharing, Operation};
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
        .parse()
        .unwrap();
    let (m, k, n) = (32, 8, 5);
    let budget = 480;
    let mut costs = CostModel::default();
    costs.operation(Operation::MatMul, (1, k, 1), 100, 10);
    costs.upload(4, 1);
    costs.download(4, 1);
    costs.matmul_sharing(
        (m, k, n),
        budget,
        false,
        MatmulSharing {
            cpu_ns: 5000,
            device_ns: 3000,
            worker_ns: 5,
        },
    );
    costs.matmul_sharing_trials((m, k, n), budget, false, 16, &[1000]);
    let mut mock = Mock {
        matmul: true,
        ..Mock::default()
    };
    let mut session = DeviceSession::new(&mut mock);
    session.set_matmul_tiling(true);
    session.set_cost_model(Some(std::sync::Arc::new(costs)));
    let pool = tensor_engine_runtime::SharedDeviceBudget::new(budget);
    for (i, (id, value)) in [
        (Some(1), 1.),
        (Some(1), 1.),
        (Some(2), 2.),
        (None, 3.),
        (None, 4.),
    ]
    .into_iter()
    .enumerate()
    {
        let x = vec![(i + 1) as f32; m * k];
        let w = vec![value; k * n];
        let mut weight = batch(&w, m, true);
        weight.descriptor.shape = vec![k, n];
        let args = [batch(&x, m, false), weight];
        let resolved = graph
            .resolve(&args.each_ref().map(|v| v.descriptor.clone()))
            .unwrap();
        let mut result = vec![f32::NAN; m * n];
        let mut out = [TensorBatchOutput {
            descriptor: resolved.output_descriptors()[0].clone(),
            rows: m,
            data: MutableBufferView::from_slice(&mut result),
        }];
        session
            .execute_shared(
                &resolved,
                &args,
                &[None, id.map(|b| [b; 16])],
                &mut out,
                budget,
                &pool,
            )
            .unwrap();
        assert_eq!(pool.usage(), (0, budget));
        assert!(result.iter().all(|&v| v == value * (k * (i + 1)) as f32));
        let stats = session.worker_stats();
        assert_eq!((stats.starts, stats.calls), (1, i + 1));
        if tensor_engine_cpu::PackedMatrix::new(&args[1]).is_some() {
            assert_eq!(stats.packs, if i < 2 { 1 } else { 2 });
            assert_eq!(stats.hits, usize::from(i > 0));
            assert_eq!(stats.packed_bytes > 0, id.is_some());
            assert!(stats.peak_packed_bytes >= k * n * 4);
        }
    }
    session.clear();
    assert_eq!(session.worker_stats(), Default::default());
}

#[test]
fn matmul_setup_costs_follow_session_and_weight_identity() {
    use tensor_engine_runtime::{CostModel, DeviceSession, MatmulSharing, Operation};
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
        .parse()
        .unwrap();
    let (m, k, n) = (32, 8, 5);
    let budget = 480;
    let x = vec![1.; m * k];
    let w = vec![2.; k * n];
    let mut weight = batch(&w, m, true);
    weight.descriptor.shape = vec![k, n];
    let args = [batch(&x, m, false), weight];
    let packed = tensor_engine_cpu::PackedMatrix::new(&args[1]).is_some();
    let resolved = graph
        .resolve(&args.each_ref().map(|v| v.descriptor.clone()))
        .unwrap();
    let mut mock = Mock {
        matmul: true,
        ..Mock::default()
    };
    let mut session = DeviceSession::new(&mut mock);
    session.set_matmul_tiling(true);
    session.set_profiling(true);
    let model = |start, validated| {
        let mut costs = CostModel::default();
        costs.operation(Operation::MatMul, (1, k, 1), 100, 10);
        costs.upload(4, 1);
        costs.download(4, 1);
        costs.matmul_sharing(
            (m, k, n),
            budget,
            false,
            MatmulSharing {
                cpu_ns: 5000,
                device_ns: 3000,
                worker_ns: 5,
            },
        );
        costs.matmul_worker_start(start);
        costs.matmul_packing((k, n), 1600);
        costs.matmul_worker((16, k, n), 1300);
        costs.matmul_worker((12, k, n), 800);
        if validated {
            costs.matmul_sharing_trials((m, k, n), budget, false, 16, &[1500]);
            costs.matmul_sharing_trials((m, k, n), budget, false, 12, &[2500]);
        }
        std::sync::Arc::new(costs)
    };
    // At 12 rows packing fits inside the concurrent time. At 16 it
    // extends that time to 2900 ns. Startup is paid before both lanes.
    for (start, validated, key, expected) in [
        (3000, false, Some(1), 0),
        (500, true, Some(1), 0),
        (100, true, Some(1), 12),
        (500, true, Some(1), if packed { 16 } else { 12 }),
        (500, true, Some(2), 12),
        (500, true, None, 12),
    ] {
        session.set_cost_model(Some(model(start, validated)));
        let mut result = vec![f32::NAN; m * n];
        session
            .execute(
                &resolved,
                &args,
                &[None, key.map(|v| [v; 16])],
                &mut [TensorBatchOutput {
                    descriptor: resolved.output_descriptors()[0].clone(),
                    rows: m,
                    data: MutableBufferView::from_slice(&mut result),
                }],
                budget,
            )
            .unwrap();
        assert_eq!(session.profile()[0].shared_cpu_rows, expected);
        assert!(result.iter().all(|&v| v == 16.));
    }
}

#[test]
fn shared_execution_returns_weights_and_budget_even_on_failure() {
    let mut g = GraphBuilder::new();
    let w = input(&mut g, Cardinality::Shared);
    let twice = g.binary(Add, w, w).unwrap();
    let graph = g.finish([twice]).unwrap();
    let arg = batch(&[2.], 1, true);
    let resolved = graph
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let pool = tensor_engine_runtime::SharedDeviceBudget::new(16);
    let mut gpu = Mock::default();
    for fail in [true, false] {
        gpu.fail = fail.then_some("finish");
        let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
        let mut out = [0f32];
        let mut outputs = [TensorBatchOutput {
            descriptor: arg.descriptor.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut out),
        }];
        let result = session.execute_shared(
            &resolved,
            std::slice::from_ref(&arg),
            &[Some([1; 16])],
            &mut outputs,
            16,
            &pool,
        );
        if fail {
            assert_eq!(result.unwrap_err().message(), "finish");
        } else {
            assert_eq!(result.unwrap().bytes, 16);
            assert_eq!(out, [4.]);
        }
        assert_eq!(pool.usage(), (0, 16));
        assert_eq!(session.cached_bytes(), 0);
        assert_eq!(session.device().live.get(), 0);
    }
}

#[test]
fn failed_prefetch_drains_the_producer_and_releases_its_allocation() {
    let mut g = GraphBuilder::new();
    let x = input(&mut g, Cardinality::PerRow);
    let a = g.binary(Add, x, x).unwrap();
    let b = g.binary(Add, a, a).unwrap();
    let c = g.unary(Sqrt, a).unwrap();
    let graph = g.finish([b, c]).unwrap();
    let arg = batch(&[2.], 1, false);
    let resolved = graph
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let mut mock = Mock {
        fail: Some("prefetch"),
        ..Default::default()
    };
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut mock);
    session.set_branch_overlap(true);
    session.set_prefetch_limit(4);
    let mut data = [[0f32]; 2];
    let mut outputs = data.each_mut().map(|d| TensorBatchOutput {
        descriptor: arg.descriptor.clone(),
        rows: 1,
        data: MutableBufferView::from_slice(d),
    });
    let err = session
        .execute(&resolved, &[arg], &[], &mut outputs, 64)
        .unwrap_err();
    assert_eq!(err.message(), "prefetch");
    assert_eq!(session.device().drains, 1);
    assert_eq!(session.device().live.get(), 0);
}

#[test]
fn streaming_keeps_shared_inputs_and_reassembles_odd_multiple_outputs() {
    use tensor_engine_runtime::DeviceSession;
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32)
        (let* ((a (add x w)) (b (add a a))) (output a b)))"
        .parse()
        .unwrap();
    let args = [
        batch(&[1., 2., 3., 4., 5.], 5, false),
        batch(&[10.], 5, true),
    ];
    let types = args.each_ref().map(|b| b.descriptor.clone());
    let graph = graph.resolve(&types).unwrap();
    let mut mock = Mock::default();
    let mut session = DeviceSession::new(&mut mock);
    let mut data = [[0f32; 5]; 2];
    let mut outputs = data.each_mut().map(|d| TensorBatchOutput {
        descriptor: types[0].clone(),
        rows: 5,
        data: MutableBufferView::from_slice(d),
    });
    let stats = session
        .execute_streaming(&graph, &args, &[None, Some([7; 16])], &mut outputs, 20)
        .unwrap();
    assert_eq!((stats.tile_rows, stats.tiles), (2, 3));
    assert_eq!((stats.uploaded_bytes, stats.downloaded_bytes), (24, 40));
    assert_eq!(stats.peak_bytes, 20);
    assert_eq!(data, [[11., 12., 13., 14., 15.], [22., 24., 26., 28., 30.]]);
}

#[test]
fn leading_tiles_rewrite_fixed_reshape_preserve_rows_and_allow_cpu_consumers() {
    let mut g = GraphBuilder::new();
    let x = g.input(
        TensorType::new(DType::Float32, ShapeConstraint::Fixed(vec![5, 2])),
        Cardinality::PerRow,
    );
    let y = g.binary(Add, x, x).unwrap();
    let z = g
        .reshape(y, [Dim::Fixed(5), Dim::Fixed(1), Dim::Fixed(2)])
        .unwrap();
    let sum = g.reduce_sum(z, 2).unwrap();
    let g = g.finish([sum]).unwrap();
    let values = (0..20).map(|i| i as f32).collect::<Vec<_>>();
    let arg = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [5, 2]),
        rows: 2,
        data: BufferView::from_slice(&values),
        is_constant: false,
    };
    let g = g.resolve(std::slice::from_ref(&arg.descriptor)).unwrap();
    let mut data = [std::mem::MaybeUninit::<f32>::uninit(); 10];
    let mut out = [TensorBatchOutput {
        descriptor: g.output_descriptors()[0].clone(),
        rows: 2,
        data: MutableBufferView::from_uninit_slice(&mut data),
    }];
    let mut gpu = Mock::default();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    let stats = session
        .execute_streaming(&g, &[arg], &[], &mut out, 32)
        .unwrap();
    assert_eq!(stats.tile_extent, Some(2));
    assert_eq!(
        (stats.tiles, stats.uploaded_bytes, stats.downloaded_bytes),
        (6, 80, 80)
    );
    for (i, v) in data.into_iter().enumerate() {
        // SAFETY: successful execution initializes every output element.
        assert_eq!(unsafe { v.assume_init() }, (8 * i + 2) as f32);
    }
}

#[test]
fn streaming_keeps_normalization_domains_intact_and_checks_inputs_first() {
    let g: Graph = "(graph (per_row x Float32) (output (softmax x)))"
        .parse()
        .unwrap();
    let arg = batch(&[1., 1., 1., 1.], 1, false);
    let g = g.resolve(std::slice::from_ref(&arg.descriptor)).unwrap();
    assert!(g.leading_tiles().is_none());
    let mut result = [0f32; 4];
    let mut gpu = Mock::default();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    let mut out = [TensorBatchOutput {
        descriptor: arg.descriptor.clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut result),
    }];
    let mut wrong = arg.clone();
    wrong.rows = 2;
    assert_eq!(
        session
            .execute_streaming(&g, &[wrong], &[], &mut out, 8)
            .unwrap_err()
            .code(),
        ErrorCode::RowCountMismatch
    );
    assert_eq!(session.device().drains, 0);
    let stats = session
        .execute_streaming(&g, &[arg], &[], &mut out, 8)
        .unwrap();
    assert_eq!(stats.tile_extent, None);
    assert_eq!(result, [0.25; 4]);
}

#[test]
fn tiled_reductions_merge_each_column_including_tail_and_duplicate_exports() {
    let graph:Graph="(graph (per_row x Float32) (let* ((a (add x x)) (s (reduce_sum x 0))) (output s (reduce_min x 0) (reduce_max x 0) (reduce_prod x 0) a s)))".parse().unwrap();
    let x = (0..34)
        .map(|i| {
            if i % 2 == 0 {
                1f32
            } else if i == 33 {
                -2.
            } else {
                2.
            }
        })
        .collect::<Vec<_>>();
    let arg = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [17, 2]),
        rows: 1,
        data: BufferView::from_slice(&x),
        is_constant: false,
    };
    let g = graph
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let mut values = g
        .output_descriptors()
        .iter()
        .map(|d| vec![0f32; d.byte_size(1).unwrap() / 4])
        .collect::<Vec<_>>();
    let mut out = values
        .iter_mut()
        .zip(g.output_descriptors())
        .map(|(v, d)| TensorBatchOutput {
            descriptor: d.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(v),
        })
        .collect::<Vec<_>>();
    let mut device = Mock::default();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut device);
    let stats = session
        .execute_streaming(&g, &[arg], &[], &mut out, 96)
        .unwrap();
    assert!(stats.tiles > 1);
    assert_eq!(values[0], [17., 30.]);
    assert_eq!(values[1], [1., -2.]);
    assert_eq!(values[2], [1., 2.]);
    assert_eq!(values[3], [1., -131072.]);
    assert_eq!(values[4], x.iter().map(|a| a * 2.).collect::<Vec<_>>());
    assert_eq!(values[5], values[0]);
}

#[test]
fn tiled_softmax_normalizes_across_tiles_and_resets_for_each_row() {
    let graph: Graph = "(graph (per_row x Float32) (output (softmax x) (reduce_max x 0)))"
        .parse()
        .unwrap();
    let mut x = [f32::NEG_INFINITY; 74];
    x[3] = 1000.;
    x[36] = 1002.;
    x[73] = -500.;
    let arg = batch(&x, 2, false);
    let g = graph
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let mut result = [std::mem::MaybeUninit::<f32>::uninit(); 74];
    let mut maxima = [0f32; 2];
    let mut out = [
        TensorBatchOutput {
            descriptor: arg.descriptor.clone(),
            rows: 2,
            data: MutableBufferView::from_uninit_slice(&mut result),
        },
        TensorBatchOutput {
            descriptor: g.output_descriptors()[1].clone(),
            rows: 2,
            data: MutableBufferView::from_slice(&mut maxima),
        },
    ];
    let mut device = Mock::default();
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut device);
    let stats = session
        .execute_streaming(&g, &[arg], &[], &mut out, 80)
        .unwrap();
    assert!(stats.tiles > 4);
    assert_eq!(maxima, [1002., -500.]);
    let p = 1. / (1. + 2f32.exp());
    for (i, v) in result.into_iter().enumerate() {
        let expected = match i {
            3 => p,
            36 => 1. - p,
            73 => 1.,
            _ => 0.,
        };
        // SAFETY: the call initialized the entire output.
        assert!((unsafe { v.assume_init() } - expected).abs() < 1e-6);
    }
}

#[test]
fn cross_tile_results_used_downstream_are_not_treated_as_local() {
    let g: Graph = "(graph (per_row x Float32) (output (add (softmax x) x)))"
        .parse()
        .unwrap();
    let r = g
        .resolve(&[TensorDescriptor::new(DType::Float32, [53])])
        .unwrap();
    assert!(r.reduction_tiles().is_none() && r.leading_tiles().is_none());
}

#[test]
fn long_last_axes_stream_as_independent_float64_lines() {
    let graph: Graph = "(graph (per_row x Float64) (output (softmax x) (reduce_sum x 1)))"
        .parse()
        .unwrap();
    let x = (0..134)
        .map(|i| if i < 67 { 1f64 } else { 3. })
        .collect::<Vec<_>>();
    let arg = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float64, [2, 67]),
        data: BufferView::from_slice(&x),
        is_constant: true,
        rows: 2,
    };
    let g = graph
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let mut p = [0f64; 268];
    let mut sum = [0f64; 4];
    let mut out = [
        TensorBatchOutput {
            descriptor: arg.descriptor.clone(),
            rows: 2,
            data: MutableBufferView::from_slice(&mut p),
        },
        TensorBatchOutput {
            descriptor: g.output_descriptors()[1].clone(),
            rows: 2,
            data: MutableBufferView::from_slice(&mut sum),
        },
    ];
    let mut gpu = Mock::default();
    let s = tensor_engine_runtime::DeviceSession::new(&mut gpu)
        .execute_streaming(&g, &[arg], &[], &mut out, 128)
        .unwrap();
    assert!(s.tiles > 4 && s.tile_extent.is_some());
    assert_eq!(sum, [67., 201., 67., 201.]);
    assert!(p.iter().all(|&v| (v - 1. / 67.).abs() < 1e-12));
}

#[test]
fn interior_sum_broadcasts_one_complete_result_per_row() {
    let g:Graph="(graph (per_row x Float32) (let* ((s (reduce_sum x 0)) (y (add x s))) (output y (reduce_sum y 0))))".parse().unwrap();
    let values = (0..106).map(|x| x as f32).collect::<Vec<_>>();
    let arg = batch(&values, 2, false);
    let g = g.resolve(std::slice::from_ref(&arg.descriptor)).unwrap();
    let mut y = [0f32; 106];
    let mut sums = [0f32; 2];
    let mut out = [
        TensorBatchOutput {
            descriptor: arg.descriptor.clone(),
            rows: 2,
            data: MutableBufferView::from_slice(&mut y),
        },
        TensorBatchOutput {
            descriptor: g.output_descriptors()[1].clone(),
            rows: 2,
            data: MutableBufferView::from_slice(&mut sums),
        },
    ];
    let mut gpu = Mock::default();
    let s = tensor_engine_runtime::DeviceSession::new(&mut gpu)
        .execute_streaming(&g, &[arg], &[], &mut out, 64)
        .unwrap();
    assert_eq!(s.summary_passes, 2);
    assert!(s.tiles > 4);
    for (i, chunk) in values.as_chunks::<53>().0.iter().enumerate() {
        let sum = chunk.iter().sum::<f32>();
        assert_eq!(sums[i], sum * 54.);
        for (j, x) in chunk.iter().enumerate() {
            assert_eq!(y[i * 53 + j], x + sum);
        }
    }
}

#[test]
fn streamed_softmax_fanout_uses_global_normalization() {
    let g:Graph="(graph (per_row x Float32) (let* ((p (softmax x)) (y (mul p p))) (output (reduce_sum y 0) p)))".parse().unwrap();
    let mut x = [-1000f32; 97];
    x[0] = 999.;
    x[96] = 1000.;
    let arg = batch(&x, 1, false);
    let g = g.resolve(std::slice::from_ref(&arg.descriptor)).unwrap();
    let mut y = [0f32; 97];
    let mut sum = [0f32];
    let mut out = [
        TensorBatchOutput {
            descriptor: g.output_descriptors()[0].clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut sum),
        },
        TensorBatchOutput {
            descriptor: arg.descriptor.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(&mut y),
        },
    ];
    let mut gpu = Mock::default();
    let s = tensor_engine_runtime::DeviceSession::new(&mut gpu)
        .execute_streaming(&g, &[arg], &[], &mut out, 96)
        .unwrap();
    assert_eq!(s.summary_passes, 2);
    assert!(s.tiles > 3);
    let p = 1. / (1. + 1f32.exp());
    assert!((y[0] - p).abs() < 1e-6 && (y[96] + p - 1.).abs() < 1e-6);
    assert!((sum[0] - p * p - (1. - p) * (1. - p)).abs() < 1e-6);
}

#[test]
fn long_lines_have_independent_global_statistics_before_consumers() {
    let g:Graph="(graph (per_row x Float64) (let* ((s (softmax x)) (p (mul s s))) (output (reduce_sum p 1))))".parse().unwrap();
    let mut x = vec![0f64; 202];
    x[201] = 1000.;
    let arg = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float64, [2, 101]),
        data: BufferView::from_slice(&x),
        rows: 1,
        is_constant: false,
    };
    let g = g.resolve(std::slice::from_ref(&arg.descriptor)).unwrap();
    let mut result = [0f64; 2];
    let mut out = [TensorBatchOutput {
        descriptor: g.output_descriptors()[0].clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut result),
    }];
    let mut gpu = Mock::default();
    let stats = tensor_engine_runtime::DeviceSession::new(&mut gpu)
        .execute_streaming(&g, &[arg], &[], &mut out, 128)
        .unwrap();
    assert_eq!(stats.summary_passes, 4);
    assert!((result[0] - 1. / 101.).abs() < 1e-12);
    assert_eq!(result[1], 1.);
}

#[test]
fn streamed_softmax_product_reads_the_matching_weight_rows() {
    let g: Graph = "(graph (per_row x Float32) (shared w Float32) (output (matmul (softmax x) w)))"
        .parse()
        .unwrap();
    let mut x = [0f32; 83];
    x[82] = 1000.;
    let w = (0..249).map(|v| v as f32).collect::<Vec<_>>();
    let args = [
        batch(&x, 1, false),
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [83, 3]),
            rows: 1,
            data: BufferView::from_slice(&w),
            is_constant: true,
        },
    ];
    let g = g
        .resolve(&args.each_ref().map(|arg| arg.descriptor.clone()))
        .unwrap();
    let mut y = [0f32; 3];
    let mut out = [TensorBatchOutput {
        descriptor: g.output_descriptors()[0].clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut y),
    }];
    let mut gpu = Mock::default();
    let stats = tensor_engine_runtime::DeviceSession::new(&mut gpu)
        .execute_streaming(&g, &args, &[None, Some([5; 16])], &mut out, 128)
        .unwrap();
    assert_eq!(stats.summary_passes, 3);
    assert_eq!(y, [246., 247., 248.]);
}

#[test]
fn contraction_streams_batched_rows_and_merges_host_partials() {
    use tensor_engine_runtime::DeviceSession;
    let (rows, m, k, n) = (3, 2, 13, 7);
    let x: Vec<_> = (0..rows * m * k).map(|v| (v % 9) as f32 - 4.).collect();
    let w: Vec<_> = (0..k * n).map(|v| (v % 5) as f32 - 2.).collect();
    let mut args = [batch(&x, rows, false), batch(&w, rows, true)];
    args[0].descriptor.shape = vec![m, k];
    args[1].descriptor.shape = vec![k, n];
    for expr in ["(matmul x w)", "(add (matmul x w) (matmul x w))"] {
        let g: Graph = format!("(graph (per_row x Float32) (shared w Float32) (output {expr}))")
            .parse()
            .unwrap();
        let g = g
            .resolve(&args.each_ref().map(|v| v.descriptor.clone()))
            .unwrap();
        let mut expected = vec![0f32; rows * m * n];
        let desc = g.output_descriptors()[0].clone();
        execute(
            &g,
            &args,
            &mut [TensorBatchOutput {
                descriptor: desc.clone(),
                rows,
                data: MutableBufferView::from_slice(&mut expected),
            }],
        )
        .unwrap();
        // One scalar multiply needs three words plus backend scratch.
        for budget in [14, 15, 55, 135, 341] {
            let mut mock = Mock {
                matmul: true,
                workspace: 3,
                ..Default::default()
            };
            let mut session = DeviceSession::new(&mut mock);
            session.set_k_tiling(true);
            session.set_k_pipeline(true);
            let mut result = vec![f32::NAN; expected.len()];
            session
                .execute(
                    &g,
                    &args,
                    &[],
                    &mut [TensorBatchOutput {
                        descriptor: desc.clone(),
                        rows,
                        data: MutableBufferView::from_slice(&mut result),
                    }],
                    budget,
                )
                .unwrap();
            assert_eq!(result, expected);
            let s = session.resources();
            assert_eq!(s.peak_bytes, session.device().peak);
            assert!(s.peak_bytes <= budget);
            assert_eq!(s.uploaded_bytes > 0, budget >= 15);
            if budget == 15 {
                assert!(s.downloaded_bytes >= rows * m * n * k * 4);
            }
            assert_eq!(session.device().live.get(), 0);
        }
    }
}

/// This mock accepts only plain panels. Preserve CPU fallback rather
/// than interpreting Q8 blocks as an array of Float32 elements.
#[test]
fn unsupported_encoded_panels_stay_on_host() {
    use tensor_engine_runtime::DeviceSession;
    let (rows, k, n) = (2, 32, 16);
    let x: Vec<_> = (0..rows * k).map(|v| (v % 9) as f32 - 4.).collect();
    let w: Vec<_> = (0..n)
        .map(|column| Q8Block {
            scale: 0x3c00u16.to_le_bytes(),
            values: std::array::from_fn(|row| ((row * 7 + column) % 11) as i8 - 5),
        })
        .collect();
    let args = [
        batch(&x, rows, false),
        TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [k, n]),
            data: BufferView::from_slice(&w),
            rows,
            is_constant: true,
        },
    ];
    let g: Graph = "(graph (per_row x Float32) (shared w Q8_0) (output (matmul x w)))"
        .parse()
        .unwrap();
    let g = g
        .resolve(&args.each_ref().map(|v| v.descriptor.clone()))
        .unwrap();
    let desc = g.output_descriptors()[0].clone();
    fn output<'a>(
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
    let mut expected = vec![0f32; rows * n];
    execute(&g, &args, &mut [output(&desc, rows, &mut expected)]).unwrap();
    // Up to one that holds the operands and the result of both rows.
    for budget in [15, 55, 135, 341, 500, 2000] {
        for streams in [false, true] {
            let mut mock = Mock {
                matmul: true,
                workspace: 3,
                ..Default::default()
            };
            let mut session = DeviceSession::new(&mut mock);
            session.set_k_tiling(true);
            session.set_k_pipeline(true);
            session.set_matmul_tiling(true);
            let mut result = vec![f32::NAN; expected.len()];
            let mut outputs = [output(&desc, rows, &mut result)];
            if streams {
                let stats = session
                    .execute_streaming(&g, &args, &[], &mut outputs, budget)
                    .unwrap();
                // The whole matrix has to fit for more than one row at once.
                let fits = budget > size_of_val(&w[..]);
                assert_eq!(stats.tile_rows, if fits { rows } else { 1 }, "{budget}");
            } else {
                session
                    .execute(&g, &args, &[], &mut outputs, budget)
                    .unwrap();
            }
            assert_eq!(result, expected, "{budget} {streams}");
        }
    }
}

/// An FP64 device without an accumulation primitive exercises host merging.
#[test]
fn double_panels_preserve_low_bits_and_respect_the_minimum_budget() {
    struct Double;
    impl Device for Double {
        type Buffer = Vec<f64>;
        fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
            (matches!(op.node, Node::MatMul { .. })
                && op.output.plain() == Some(DType::Float64)
                && op
                    .operands
                    .iter()
                    .all(|v| v.descriptor.plain() == Some(DType::Float64)))
            .then_some(0)
        }
        fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
            Ok(data.as_slice::<f64>()?.to_vec())
        }
        fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
            assert_eq!(buffer.len() * 8, data.len());
            for (word, &v) in data.as_chunks_mut::<8>().0.iter_mut().zip(buffer) {
                *word = v.to_ne_bytes();
            }
            Ok(())
        }
        fn compute(
            &mut self,
            op: &DeviceOp<'_>,
            inputs: &[&Self::Buffer],
        ) -> Result<Self::Buffer, TensorError> {
            let k = op.operands[0].descriptor.shape[0];
            let n = op.output.shape[0];
            let mut y = vec![0.; op.rows * n];
            for (x, row) in inputs[0].chunks_exact(k).zip(y.chunks_exact_mut(n)) {
                for (&v, w) in x.iter().zip(inputs[1].chunks_exact(n)) {
                    for (dst, &weight) in row.iter_mut().zip(w) {
                        *dst += v * weight;
                    }
                }
            }
            Ok(y)
        }
    }
    let graph: Graph = "(graph (per_row x Float64) (shared w Float64) (output (matmul x w)))"
        .parse()
        .unwrap();
    let (rows, k, n) = (3, 13, 7);
    let low = 2f64.powi(-40);
    let x: Vec<_> = (0..rows * k).map(|i| (i % 5) as f64 + low).collect();
    let w: Vec<_> = (0..k * n).map(|i| (i % 11) as f64 - 5.).collect();
    let args = [
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float64, [k]),
            rows,
            is_constant: false,
            data: BufferView::from_slice(&x),
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float64, [k, n]),
            rows,
            is_constant: true,
            data: BufferView::from_slice(&w),
        },
    ];
    let g = graph
        .resolve(&args.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    let expected: Vec<_> = (0..rows * n)
        .map(|i| {
            (0..k)
                .map(|p| x[i / n * k + p] * w[p * n + i % n])
                .sum::<f64>()
        })
        .collect();
    assert!(expected.iter().any(|&v| v != f64::from(v as f32)));
    for (split_k, budget) in [
        (true, 23),
        (true, 24),
        (true, 88),
        (true, 256),
        (false, 216),
        (false, 400),
    ] {
        let mut device = Double;
        let mut session = tensor_engine_runtime::DeviceSession::new(&mut device);
        session.set_matmul_tiling(true);
        session.set_k_tiling(split_k);
        session.set_k_pipeline(true);
        let mut actual = vec![f64::NAN; rows * n];
        session
            .execute(
                &g,
                &args,
                &[],
                &mut [TensorBatchOutput {
                    descriptor: g.output_descriptors()[0].clone(),
                    rows,
                    data: MutableBufferView::from_slice(&mut actual),
                }],
                budget,
            )
            .unwrap();
        assert_eq!(actual, expected);
        let stats = session.resources();
        assert!(stats.peak_bytes <= budget);
        assert_eq!(stats.uploaded_bytes > 0, budget >= 24);
        if budget == 24 {
            assert_eq!(stats.peak_bytes, 24);
            assert_eq!(stats.downloaded_bytes, 8 * rows * k * n);
        }
        if !split_k {
            assert_eq!(stats.downloaded_bytes, 8 * rows * n);
        }
    }
}

#[test]
fn overlapping_row_tiles_spill_once_for_multiple_cpu_readers() {
    let graph: Graph = "(graph (per_row x Float32) (per_row z Float32)
    (let* ((a (add x x)) (b (add a a)) (c (add b b)) (d (add a z)))
    (output (add c z) (add d z) (add a z))))"
        .parse()
        .unwrap();
    let rows = 19;
    let x = (1..=rows).map(|i| i as f32).collect::<Vec<_>>();
    let z = vec![3.; rows];
    let inputs = [batch(&x, rows, false), batch(&z, rows, false)];
    let g = graph
        .resolve(&inputs.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    for budget in [32, 48, 256] {
        let mut gpu = Mock::default();
        let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
        session.set_branch_overlap(true);
        session.set_tile_overlap(true);
        session.set_host_inputs([1]);
        let mut values = [vec![0f32; rows], vec![0f32; rows], vec![0f32; rows]];
        let mut outputs = values
            .iter_mut()
            .map(|v| TensorBatchOutput {
                descriptor: inputs[0].descriptor.clone(),
                rows,
                data: MutableBufferView::from_slice(v),
            })
            .collect::<Vec<_>>();
        let s = session
            .execute_streaming(&g, &inputs, &[], &mut outputs, budget)
            .unwrap();
        for (i, &v) in x.iter().enumerate() {
            assert_eq!(values[0][i], 8. * v + 3.);
            assert_eq!(values[1][i], 2. * v + 6.);
            assert_eq!(values[2][i], 2. * v + 3.);
        }
        assert_eq!(s.uploaded_bytes, 4 * rows);
        assert_eq!(s.downloaded_bytes, 8 * rows);
        drop(session);
        assert_eq!(s.peak_bytes, gpu.peak);
        assert!(s.peak_bytes <= budget);
        assert_eq!(gpu.live.get(), 0);
        if budget == 256 {
            assert_eq!(s.consumer_tiles, 0);
        } else {
            assert_eq!(s.consumer_tiles, s.tiles);
            assert_eq!(s.tile_rows, budget / 8);
            let spilled = rows / s.tile_rows + usize::from(3 * (rows % s.tile_rows) * 4 > budget);
            assert_eq!(s.evictions, spilled);
            assert_eq!(s.spill_bytes, rows.min(spilled * s.tile_rows) * 4);
        }
    }
}

#[test]
fn tile_handoff_drains_after_either_stage_fails() {
    let graph: Graph = "(graph (per_row x Float32) (per_row i UInt32)
        (output (gather (add x x) i 0)))"
        .parse()
        .unwrap();
    let rows = 17;
    let x = vec![1f32; rows];
    let mut indices = vec![0u32; rows];
    indices[5] = 3;
    let inputs = [
        batch(&x, rows, false),
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::UInt32, [1]),
            data: BufferView::from_slice(&indices),
            rows,
            is_constant: false,
        },
    ];
    let g = graph
        .resolve(&inputs.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    for fail in [None, Some("download"), Some("finish")] {
        let mut gpu = Mock {
            fail,
            ..Default::default()
        };
        let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
        session.set_branch_overlap(true);
        session.set_tile_overlap(true);
        let mut values = vec![0f32; rows];
        let error = session
            .execute_streaming(
                &g,
                &inputs,
                &[],
                &mut [TensorBatchOutput {
                    descriptor: g.output_descriptors()[0].clone(),
                    rows,
                    data: MutableBufferView::from_slice(&mut values),
                }],
                32,
            )
            .unwrap_err();
        assert_eq!(
            error.code(),
            if fail.is_some() {
                ErrorCode::Internal
            } else {
                ErrorCode::IndexOutOfRange
            }
        );
        assert_eq!(session.resources(), Default::default());
        assert_eq!(session.cached_bytes(), 0);
        drop(session);
        assert!(gpu.drains > 0);
        assert_eq!(gpu.live.get(), 0);
    }
}

#[test]
fn consumer_only_tile_is_exported_before_a_reusable_weight() {
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32) (per_row z Float32)
    (let* ((a (matmul x w)) (b (add a a)) (c (add b b)))
    (output (add a z) (add c z))))"
        .parse()
        .unwrap();
    let rows = 13;
    let x = vec![2f32; rows];
    let mut w = batch(&[3.], rows, true);
    w.descriptor.shape = vec![1, 1];
    let inputs = [batch(&x, rows, false), w, batch(&x, rows, false)];
    let g = graph
        .resolve(&inputs.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    let mut gpu = Mock {
        matmul: true,
        ..Default::default()
    };
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    session.set_host_inputs([2]);
    session.set_branch_overlap(true);
    session.set_tile_overlap(true);
    for expected_weight_bytes in [4, 0] {
        let mut values = [vec![0f32; rows], vec![0f32; rows]];
        let mut outputs = values
            .iter_mut()
            .map(|v| TensorBatchOutput {
                descriptor: inputs[0].descriptor.clone(),
                rows,
                data: MutableBufferView::from_slice(v),
            })
            .collect::<Vec<_>>();
        let s = session
            .execute_streaming(&g, &inputs, &[None, Some([3; 16]), None], &mut outputs, 36)
            .unwrap();
        assert_eq!(s.consumer_tiles, 4);
        assert_eq!(s.uploaded_bytes, rows * 4 + expected_weight_bytes);
        assert_eq!(s.downloaded_bytes, rows * 8);
        assert_eq!(s.evictions, 3);
        assert_eq!(s.spill_bytes, 48);
        assert_eq!(s.peak_bytes, 36);
        assert_eq!(session.cached_bytes(), 4);
        assert_eq!(values, [vec![8.; rows], vec![26.; rows]]);
    }
}

#[test]
fn input_lookahead_protects_active_storage_and_evicts_only_demand_victims() {
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32) (per_row y Float32)
    (let* ((a (add x w)) (b (add a a))) (output (add b y))))"
        .parse()
        .unwrap();
    let inputs = [
        batch(&[1.; 4], 1, false),
        batch(&[2.; 4], 1, true),
        batch(&[3.; 4], 1, false),
    ];
    let g = graph
        .resolve(&inputs.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    for (budget, limit, early, evictions) in [
        (52, 0, false, 1),
        (52, 15, false, 1),
        (52, 16, true, 1),
        (68, 16, true, 0),
        (51, 16, false, 0),
    ] {
        let mut gpu = Mock {
            workspace: 4,
            ..Default::default()
        };
        let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
        session.set_input_prefetch_limit(limit);
        let mut values = [0f32; 4];
        session
            .execute(
                &g,
                &inputs,
                &[None, Some([1; 16]), None],
                &mut [TensorBatchOutput {
                    descriptor: inputs[0].descriptor.clone(),
                    rows: 1,
                    data: MutableBufferView::from_slice(&mut values),
                }],
                budget,
            )
            .unwrap();
        assert_eq!(values, [9.; 4]);
        let s = session.resources();
        assert_eq!(s.evictions, evictions);
        assert_eq!(s.prefetched_input_bytes, usize::from(early) * 16);
        assert_eq!(s.spill_bytes + s.reload_bytes, 0);
        assert!(s.peak_bytes <= budget);
        if early {
            assert_eq!(session.device().early_inputs, [(2, 16)]);
        }
        if budget >= 52 {
            assert_eq!((s.uploaded_bytes, s.downloaded_bytes), (48, 16));
        }
        drop(session);
        assert_eq!(gpu.live.get(), 0);
    }
}

#[test]
fn failed_input_prefetch_drains_the_producer_and_releases_storage() {
    let graph: Graph = "(graph (per_row x Float32) (per_row y Float32)
    (output (add (add x x) y)))"
        .parse()
        .unwrap();
    let inputs = [batch(&[1.; 4], 1, false), batch(&[2.; 4], 1, false)];
    let g = graph
        .resolve(&inputs.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    let mut gpu = Mock {
        fail: Some("input prefetch"),
        ..Default::default()
    };
    let mut session = tensor_engine_runtime::DeviceSession::new(&mut gpu);
    session.set_input_prefetch_limit(16);
    let mut values = [0f32; 4];
    let error = session
        .execute(
            &g,
            &inputs,
            &[],
            &mut [TensorBatchOutput {
                descriptor: inputs[0].descriptor.clone(),
                rows: 1,
                data: MutableBufferView::from_slice(&mut values),
            }],
            48,
        )
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::Internal);
    assert_eq!(session.resources(), Default::default());
    drop(session);
    assert_eq!(gpu.live.get(), 0);
    assert_eq!(gpu.drains, 1);
}

#[test]
fn critical_path_accounts_for_upload_fences_and_keeps_placement() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};
    let graph: Graph = "(graph (per_row x Float32) (per_row y Float32) (per_row h Float32)
        (output (add x x) (add y y) (add h h)))"
        .parse()
        .unwrap();
    let args = [
        batch(&[2.; 4], 1, false),
        batch(&[4.], 1, false),
        batch(&[3.; 2], 1, false),
    ];
    let g = graph
        .resolve(&args.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    for (complete, prefetch) in [(false, false), (true, false), (true, true)] {
        let mut costs = CostModel::default();
        costs.operation(Operation::Add, (1, 4, 4), 500, 100);
        costs.operation(Operation::Add, (1, 1, 1), 500, 1);
        if complete {
            costs.operation(Operation::Add, (1, 2, 2), 50, 500);
        }
        costs.upload(4, 10);
        costs.upload(16, 10);
        costs.download(4, 5);
        costs.download(16, 5);
        let mut mock = Mock::default();
        let mut session = DeviceSession::new(&mut mock);
        session.set_branch_overlap(true);
        session.set_branch_cost_model(Some(std::sync::Arc::new(costs)));
        session.set_host_inputs([2]);
        if prefetch {
            session.set_input_prefetch_limit(4);
        }
        let mut values = [vec![0f32; 4], vec![0.; 1], vec![0.; 2]];
        let mut outputs = values
            .iter_mut()
            .zip(&args)
            .map(|(v, a)| TensorBatchOutput {
                descriptor: a.descriptor.clone(),
                rows: 1,
                data: MutableBufferView::from_slice(v),
            })
            .collect::<Vec<_>>();
        session.execute(&g, &args, &[], &mut outputs, 64).unwrap();
        let stats = session.resources();
        // Demand: X upload 10 + GPU 100 + Y upload 10 + max(GPU 1,
        // CPU 50) + two exports 10. Drain Y first to overlap X with CPU.
        // With early upload both kernels can already overlap the CPU.
        assert_eq!(
            stats.branch_ns,
            complete.then_some(if prefetch { (121, 121) } else { (180, 131) })
        );
        assert_eq!((stats.uploaded_bytes, stats.downloaded_bytes), (20, 20));
        assert_eq!(stats.prefetched_input_bytes, if prefetch { 4 } else { 0 });
        let first = if complete && !prefetch {
            vec![4.]
        } else {
            vec![2.; 4]
        };
        assert_eq!(session.device().events[0], Upload(first));
        assert_eq!(session.device().queued, 2);
        assert_eq!(values, [vec![4.; 4], vec![8.], vec![6.; 2]]);
    }
}

#[test]
fn critical_path_fences_both_directions_once_per_owner() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};
    let graph: Graph = "(graph (per_row x Float32) (per_row h Float32)
        (let* ((a (add x x)) (b (add a h))) (output (add b b) a)))"
        .parse()
        .unwrap();
    let args = [batch(&[1.], 1, false), batch(&[3.], 1, false)];
    let g = graph
        .resolve(&args.each_ref().map(|a| a.descriptor.clone()))
        .unwrap();
    let mut costs = CostModel::default();
    costs.operation(Operation::Add, (1, 1, 1), 11, 17);
    costs.upload(4, 7);
    costs.download(4, 5);
    let mut mock = Mock::default();
    let mut session = DeviceSession::new(&mut mock);
    session.set_branch_overlap(true);
    session.set_host_inputs([1]);
    session.set_branch_cost_model(Some(std::sync::Arc::new(costs)));
    for budget in [8, 12] {
        let mut values = [[0f32]; 2];
        let mut outputs = values.each_mut().map(|v| TensorBatchOutput {
            descriptor: args[0].descriptor.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(v),
        });
        session
            .execute(&g, &args, &[], &mut outputs, budget)
            .unwrap();
        assert_eq!(values, [[10.], [2.]]);
        let s = session.resources();
        // The CPU downloads a once. Re-exporting a and reading b twice
        // do not incur extra transfers, even when the GPU copy of a spills.
        assert_eq!(s.branch_ns, Some((69, 69)));
        assert_eq!((s.uploaded_bytes, s.downloaded_bytes), (8, 8));
        assert_eq!(s.evictions, usize::from(budget == 8));
        assert_eq!(s.spill_bytes, 0);
        assert!(s.peak_bytes <= budget);
    }
}

#[test]
fn shared_model_identity_aliases_and_ownership() {
    use tensor_engine_runtime::{ModelRequest, SharedModelCache};
    let device = Mock::default();
    let live = device.live.clone();
    let mut pool = SharedModelCache::new(device, 128);
    let graph:Graph="(graph (per_row x Float32) (shared w Float32) (shared v Float32) (output (add x (add w v))))".parse().unwrap();
    let run = |pool: &mut SharedModelCache<Mock>,
               id,
               n,
               keys: [Option<[u8; 16]>; 2],
               request: &ModelRequest| {
        let inputs = [
            batch(&[1.; 4][..n], 1, false),
            batch(&[2.; 4][..n], 1, true),
            batch(&[2.; 4][..n], 1, true),
        ];
        let types = inputs.each_ref().map(|b| b.descriptor.clone());
        let g = graph.resolve(&types).unwrap();
        let mut out = vec![0f32; n];
        let stats = pool.execute_cancellable(
            id,
            n * 16,
            &g,
            &inputs,
            &[Some([1; 16]), keys[0], keys[1]],
            &mut [TensorBatchOutput {
                descriptor: types[0].clone(),
                rows: 1,
                data: MutableBufferView::from_slice(&mut out),
            }],
            request,
        )?;
        assert_eq!(out, vec![5.; n]);
        Ok::<_, TensorError>(stats)
    };
    let k = Some([1; 16]);
    let call = |p: &mut SharedModelCache<Mock>, id, n, keys| {
        run(p, id, n, keys, &ModelRequest::default()).unwrap()
    };
    assert_eq!(call(&mut pool, 1, 4, [k, k]).uploaded_bytes, 32);
    assert_eq!(live.get(), 16);
    assert_eq!(call(&mut pool, 2, 4, [None, k]).matched_weight_bytes, 16);
    assert_eq!(call(&mut pool, 3, 2, [k, k]).matched_weight_bytes, 0);
    assert_eq!(live.get(), 24);
    let request = ModelRequest::default();
    assert!(request.cancel());
    assert_eq!(
        run(&mut pool, 2, 4, [None, None], &request)
            .unwrap_err()
            .code(),
        ErrorCode::Cancelled
    );
    pool.release(1);
    assert_eq!(live.get(), 24);
    pool.release(2);
    assert_eq!(live.get(), 8);
    pool.set_budget(0);
    assert_eq!(live.get(), 0);
    assert_eq!(call(&mut pool, 3, 2, [k, k]).uploaded_bytes, 0);
    assert_eq!(pool.bytes(), 0);
}

#[test]
fn shared_model_hits_cannot_be_evicted_to_make_phantom_room() {
    use tensor_engine_runtime::SharedModelCache;
    let device = Mock::default();
    let live = device.live.clone();
    let mut pool = SharedModelCache::new(device, 64);
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32) (output (add (add x x) w)))"
        .parse()
        .unwrap();
    let inputs = [batch(&[1.; 4], 1, false), batch(&[2.; 4], 1, true)];
    let types = inputs.each_ref().map(|i| i.descriptor.clone());
    let g = graph.resolve(&types).unwrap();
    let call = |pool: &mut SharedModelCache<Mock>, id, key| {
        let mut out = [0f32; 4];
        let stats = pool
            .execute(
                id,
                64,
                &g,
                &inputs,
                &[None, key],
                &mut [TensorBatchOutput {
                    descriptor: types[0].clone(),
                    data: MutableBufferView::from_slice(&mut out),
                    rows: 1,
                }],
            )
            .unwrap();
        assert_eq!(out, [4.; 4]);
        stats
    };
    let key = Some([42; 16]);
    call(&mut pool, 1, key);
    pool.set_budget(32);
    let stats = call(&mut pool, 2, key);
    assert_eq!(stats.matched_weight_bytes, 16);
    assert_eq!(stats.uploaded_bytes, 0);
    assert!(stats.peak_bytes <= 32);
    pool.release(1);
    assert_eq!(live.get(), 16);
    pool.set_budget(64);
    call(&mut pool, 2, None);
    assert_eq!(live.get(), 0);
}

#[test]
fn host_stream_replays_global_summaries_and_orders_each_output() {
    use tensor_engine_runtime::{DeviceSession, TileIo};
    struct Io {
        x: Vec<u8>,
        out: Vec<Vec<u8>>,
        stop: bool,
    }
    impl TileIo for Io {
        fn read(&mut self, i: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
            assert_eq!(i, 0);
            dst.copy_from_slice(&self.x[offset..offset + dst.len()]);
            Ok(())
        }
        fn write(&mut self, i: usize, offset: usize, src: &[u8]) -> Result<(), TensorError> {
            assert_eq!(offset, self.out[i].len());
            self.out[i].extend_from_slice(src);
            Ok(())
        }
        fn cancelled(&self) -> bool {
            self.stop && !self.out[0].is_empty()
        }
    }
    let x: Vec<_> = (0..3 * 127).map(|i| (i % 13) as f32 - 6.).collect();
    let input = batch(&x, 3, false);
    let mut d = Mock::default();
    let mut s = DeviceSession::new(&mut d);
    for expr in [
        "(add x x) (reduce_sum x 0)",
        "(softmax x)",
        "(add x (reduce_sum x 0))",
        "(mul (reduce_sum x 0) (reduce_sum x 0))",
        "(reduce_max (softmax x) 0)",
    ] {
        let graph: Graph = format!("(graph (per_row x Float32) (output {expr}))")
            .parse()
            .unwrap();
        let g = graph
            .resolve(std::slice::from_ref(&input.descriptor))
            .unwrap();
        let mut reference = g
            .output_descriptors()
            .iter()
            .map(|d| vec![0f32; d.byte_size(3).unwrap() / 4])
            .collect::<Vec<_>>();
        let mut targets = reference
            .iter_mut()
            .zip(g.output_descriptors())
            .map(|(v, d)| TensorBatchOutput {
                descriptor: d.clone(),
                rows: 3,
                data: MutableBufferView::from_slice(v),
            })
            .collect::<Vec<_>>();
        execute(&g, std::slice::from_ref(&input), &mut targets).unwrap();
        let mut io = Io {
            x: input.data.as_slice().unwrap().to_vec(),
            out: vec![Vec::new(); reference.len()],
            stop: false,
        };
        for budget in [256, 2400, 16384] {
            let r = s.execute_host_stream(&g, 3, budget, 128, &mut io).unwrap();
            assert!(r.host_reserved_peak <= budget && r.device.peak_bytes <= 128);
            if budget == 256 && expr == "(softmax x)" {
                assert_eq!(r.read_bytes, io.x.len() * 3);
                assert_eq!(r.device.summary_passes, 6);
            }
            for (out, expected) in io.out.iter_mut().zip(&reference) {
                assert_eq!(out.len(), expected.len() * 4);
                for (a, b) in out.as_chunks::<4>().0.iter().zip(expected) {
                    assert!((f32::from_ne_bytes(*a) - b).abs() < 1e-5);
                }
                out.clear();
            }
        }
        assert_eq!(
            s.execute_host_stream(&g, 3, 1, 128, &mut io)
                .unwrap_err()
                .code(),
            ErrorCode::ResourceExhausted
        );
        io.stop = true;
        assert_eq!(
            s.execute_host_stream(&g, 3, 256, 128, &mut io)
                .unwrap_err()
                .code(),
            ErrorCode::Cancelled
        );
    }
}

#[test]
fn host_stream_reuses_shared_input_and_releases_buffers_on_sink_error() {
    use tensor_engine_runtime::{DeviceSession, TileIo};
    struct Source {
        shared: usize,
        position: usize,
        fail: bool,
    }
    impl TileIo for Source {
        fn read(&mut self, slot: usize, start: usize, dst: &mut [u8]) -> Result<(), TensorError> {
            if slot == 1 {
                assert_eq!((start, dst.len()), (0, 16));
                self.shared += 1;
            }
            for (i, word) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let v = if slot == 1 {
                    10.0
                } else {
                    (start / 8 + i) as f64
                };
                *word = v.to_ne_bytes();
            }
            Ok(())
        }
        fn write(&mut self, slot: usize, start: usize, data: &[u8]) -> Result<(), TensorError> {
            assert_eq!((slot, start), (0, self.position));
            if self.fail && start > 0 {
                return Err(TensorError::new(ErrorCode::Internal, "sink failed"));
            }
            for (i, b) in data.as_chunks::<8>().0.iter().enumerate() {
                assert_eq!(f64::from_ne_bytes(*b), (start / 8 + i) as f64 + 10.);
            }
            self.position += data.len();
            Ok(())
        }
    }
    let graph: Graph = "(graph (per_row x Float64) (shared bias Float64) (output (add x bias)))"
        .parse()
        .unwrap();
    let ty = TensorDescriptor::new(DType::Float64, [2]);
    let g = graph.resolve(&[ty.clone(), ty]).unwrap();
    let mut source = Source {
        shared: 0,
        position: 0,
        fail: true,
    };
    let mut d = Mock::default();
    let mut session = DeviceSession::new(&mut d);
    session
        .execute_host_stream(&g, 0, 0, 0, &mut source)
        .unwrap();
    assert_eq!(source.shared, 0);
    assert_eq!(
        session
            .execute_host_stream(&g, 7, 128, 0, &mut source)
            .unwrap_err()
            .code(),
        ErrorCode::Internal
    );
    assert_eq!((source.shared, source.position), (1, 32));
    source.position = 0;
    source.fail = false;
    let stats = session
        .execute_host_stream(&g, 7, 128, 0, &mut source)
        .unwrap();
    assert_eq!((source.shared, source.position), (2, 112));
    assert_eq!((stats.read_bytes, stats.written_bytes), (128, 112));
    assert_eq!(stats.device.tiles, 4);
}

#[path = "common/tile_sum.rs"]
mod tile_sum;
#[test]
fn tiled_sum_precision() {
    tile_sum::check(&mut Mock::default(), false, false);
}

#[test]
fn bounded_sum_rounds_once_before_downstream_consumers() {
    use tensor_engine_runtime::{DeviceSession, TileIo};
    struct Ranges(Vec<u8>, Vec<u8>);
    impl TileIo for Ranges {
        fn read(&mut self, _: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
            dst.copy_from_slice(&self.0[offset..offset + dst.len()]);
            Ok(())
        }
        fn write(&mut self, _: usize, offset: usize, src: &[u8]) -> Result<(), TensorError> {
            assert_eq!(offset, self.1.len());
            self.1.extend_from_slice(src);
            Ok(())
        }
    }
    let mut mock = Mock::default();
    let mut s = DeviceSession::new(&mut mock);
    for ty in [DType::Float32, DType::Int8] {
        let ir: Graph =
            format!("(graph (per_row x {ty:?}) (let* ((a (reduce_sum x 0))) (output (add a a))))")
                .parse()
                .unwrap();
        let g = ir.resolve(&[TensorDescriptor::new(ty, [1024])]).unwrap();
        for budget in [256, 512, 16384] {
            let width = (budget - 64) / ty.width();
            for pos in [1, width - 1, width].map(|p| p.min(1022)) {
                let mut io = Ranges(vec![0; ty.width() * 1024], Vec::new());
                let expected = if ty == DType::Float32 {
                    for (i, x) in [(0, 16777216f32), (pos, 1.), (1023, -16777216.)] {
                        io.0[i * 4..][..4].copy_from_slice(&x.to_ne_bytes());
                    }
                    2f32.to_ne_bytes().to_vec()
                } else {
                    io.0[0] = 100;
                    io.0[pos] = 100;
                    io.0[1023] = (-100i8) as u8;
                    vec![127]
                };
                let stats = s.execute_host_stream(&g, 1, budget, 0, &mut io).unwrap();
                assert_eq!(io.1, expected);
                assert!(stats.host_reserved_peak <= budget);
                if budget < 1024 {
                    assert_eq!(stats.device.summary_passes, 1);
                }
            }
        }
    }
}

#[path = "common/integer_panels.rs"]
mod integer_panels;
#[test]
fn integer_k_panels() {
    integer_panels::all(&mut Mock::default(), false);
}

#[test]
fn cpu_integer_panels_keep_tail_columns_and_rows() {
    use std::num::NonZeroUsize;
    let (rows, k, n) = (3, 41, 67);
    let a: Vec<i16> = (0..rows * k).map(|i| i as i16 - 40).collect();
    let b: Vec<i16> = (0..k * n).map(|i| (i % 19) as i16 - 9).collect();
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Int16, [k]),
        rows,
        is_constant: false,
        data: BufferView::from_slice(&a),
    };
    let rhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Int16, [k, n]),
        rows,
        is_constant: true,
        data: BufferView::from_slice(&b),
    };
    let run = |d| {
        let mut v = vec![0i16; rows * n];
        let mut out = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Int16, [n]),
            rows,
            data: MutableBufferView::from_slice(&mut v),
        };
        if let Some(depth) = NonZeroUsize::new(d) {
            tensor_engine_cpu::matmul_integer_tiled(&lhs, &rhs, &mut out, depth).unwrap();
        } else {
            tensor_engine_cpu::matmul(&lhs, &rhs, &mut out).unwrap();
        }
        v
    };
    let expected = run(0);
    for depth in [1, 8, 41, 55] {
        assert_eq!(run(depth), expected);
    }
}

#[path = "common/axis_tiles.rs"]
mod axis_tiles;
#[test]
fn axis_tiles() {
    axis_tiles::check(&mut Mock::default(), false);
}

#[path = "common/storage.rs"]
mod storage;
#[test]
fn storage_panels() {
    let mut d = Mock {
        matmul: true,
        ..Default::default()
    };
    storage::check(&mut d);
    assert_eq!(d.live.get(), 0);
}

#[test]
fn resident_slice_counts_the_owner_download_and_view_upload() {
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let mut pipeline = ResidentPipeline::new(Mock::default(), 128, EvictionPolicy::Lru, 1);
    let graph = "(graph (per_row x Float32) (output (slice (add x x) 0 1 2)))";
    let result = pipeline
        .submit(
            1,
            graph.parse().unwrap(),
            &[batch(&[1., 2., 3., 4.], 1, false)],
            &[None],
            &[],
            1,
            128,
        )
        .unwrap();
    assert_eq!(result.buffers[0].values, [4., 6.]);
    assert_eq!(result.resources.downloaded_bytes, 16);
    assert_eq!(result.resources.uploaded_bytes, 16 + 8);
}

#[test]
fn resident_programs_follow_shape_rows_and_graph_identity() {
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let mock = Mock::default();
    let builds = mock.fusion_builds.clone();
    let mut p = ResidentPipeline::new(mock, 128, EvictionPolicy::Lru, 1).with_fusion();
    let add = "(graph (per_row x Float32) (output (add x x)))";
    let triple = "(graph (per_row x Float32) (output (add (add x x) x)))";
    for (graph, width, rows, expected, hits, factor) in [
        (add, 1, 1, 1, 0, 2.),
        (add, 1, 1, 1, 1, 2.),
        (add, 2, 1, 2, 1, 2.),
        (add, 2, 2, 3, 1, 2.),
        (add, 2, 1, 4, 1, 2.),
        (triple, 2, 1, 4, 1, 3.),
        (add, 2, 1, 5, 1, 2.),
    ] {
        let values = vec![expected as f32; width * rows];
        let result = p
            .submit(
                1,
                graph.parse().unwrap(),
                &[batch(&values, rows, false)],
                &[None],
                &[],
                rows,
                128,
            )
            .unwrap();
        assert_eq!(
            result.buffers[0].values,
            vec![factor * expected as f32; width * rows]
        );
        assert_eq!(builds.get(), expected);
        assert_eq!(p.plan_hits(), hits);
    }
    p.finish().unwrap();
}

#[test]
fn resident_plans_reuse_only_equivalent_fusion_budgets() {
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let mut p = ResidentPipeline::new(Mock::default(), 128, EvictionPolicy::Lru, 2).with_fusion();
    // The selector checks both argument byte lengths plus the result (12).
    // Physical placement charges the repeated argument only once (8).
    for (budget, hits) in [(8, 0), (11, 1), (12, 1), (128, 2), (8, 3)] {
        p.set_budget(budget);
        let result = p
            .submit(
                1,
                "(graph (per_row x Float32) (output (add x x)))"
                    .parse()
                    .unwrap(),
                &[batch(&[3.], 1, false)],
                &[None],
                &[],
                1,
                budget,
            )
            .unwrap();
        assert_eq!(result.buffers[0].values, [6.]);
        assert_eq!(p.plan_hits(), hits, "budget {budget}");
        p.finish().unwrap();
    }
}

#[test]
fn resident_plans_recheck_shape_topology_and_capacity() {
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let mut p = ResidentPipeline::new(Mock::default(), 128, EvictionPolicy::Lru, 1);
    let add = "(graph (per_row x Float32) (output (add x x)))";
    let triple = "(graph (per_row x Float32) (output (add (add x x) x)))";
    for (id, graph, width, hits, factor) in [
        (1, add, 1, 0, 2.),
        (1, add, 1, 1, 2.),
        (1, add, 2, 1, 2.),
        (1, triple, 2, 1, 3.),
        (2, add, 2, 1, 2.),
        (1, triple, 2, 1, 3.),
        (1, triple, 2, 2, 3.),
    ] {
        let values = vec![id as f32; width];
        let result = p
            .submit(
                id,
                graph.parse().unwrap(),
                &[batch(&values, 1, false)],
                &[None],
                &[],
                1,
                128,
            )
            .unwrap();
        assert_eq!(result.buffers[0].values, vec![factor * id as f32; width]);
        assert_eq!(p.plan_hits(), hits);
    }
    p.finish().unwrap();
    p.set_budget(1);
    assert!(
        p.submit(
            1,
            triple.parse().unwrap(),
            &[batch(&[1., 2.], 1, false)],
            &[None],
            &[],
            1,
            128
        )
        .is_err()
    );
}

#[test]
fn resident_finish_discards_weights_across_slots_on_deferred_failure() {
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let device = Mock {
        fail: Some("finish"),
        ..Mock::default()
    };
    let live = device.live.clone();
    let mut p = ResidentPipeline::new(device, 128, EvictionPolicy::Lru, 2);
    for id in [1, 2] {
        let mut g = GraphBuilder::new();
        let x = input(&mut g, Cardinality::PerRow);
        let w = input(&mut g, Cardinality::Shared);
        let sum = g.binary(Add, x, w).unwrap();
        p.submit(
            id,
            g.finish([sum]).unwrap(),
            &[batch(&[1.], 1, false), batch(&[2.], 1, true)],
            &[None, None],
            &[None, Some([1; 16])],
            1,
            32,
        )
        .unwrap();
    }
    assert_eq!(p.cached_bytes(), 8);
    assert_eq!(p.finish().unwrap_err().message(), "finish");
    assert_eq!(live.get(), 0);
    p.finish().unwrap();
}

#[test]
fn cancelled_resident_chain_drops_unpublished_outputs() {
    use tensor_engine_runtime::{EvictionPolicy, ModelRequest, ResidentPipeline};
    let device = Mock::default();
    let live = device.live.clone();
    let mut p = ResidentPipeline::new(device, 128, EvictionPolicy::Lru, 1);
    let graph = "(graph (per_row x Float32) (output (add x x)))";
    for cancel in [true, false] {
        let request = ModelRequest::default();
        let result = p.run_cancellable(&request, |chain| {
            let out = chain.submit(
                1,
                graph.parse().unwrap(),
                &[batch(&[3.], 1, false)],
                &[None],
                &[],
                1,
                32,
            )?;
            if cancel {
                assert!(request.cancel());
            }
            Ok(out)
        });
        if cancel {
            assert_eq!(result.err().unwrap().code(), ErrorCode::Cancelled);
        } else {
            assert_eq!(result.unwrap().buffers[0].values, [6.]);
        }
        assert_eq!(live.get(), 0);
    }
}

#[test]
fn resident_variant_capacity_is_global_and_promotes_hits() {
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let mut p = ResidentPipeline::new(Mock::default(), 128, EvictionPolicy::Lru, 2);
    for (id, width, hit) in [
        (1, 1, false),
        (1, 2, false),
        (1, 1, true),
        (2, 2, false),
        (1, 1, true),
        (1, 2, false),
    ] {
        let before = p.plan_hits();
        let x = vec![id as f32; width];
        let result = p
            .submit(
                id,
                "(graph (per_row x Float32) (output (add x x)))"
                    .parse()
                    .unwrap(),
                &[batch(&x, 1, false)],
                &[None],
                &[],
                1,
                128,
            )
            .unwrap();
        assert_eq!(result.buffers[0].values, vec![2. * id as f32; width]);
        assert_eq!(p.plan_hits() != before, hit);
    }
    let s = p.plan_stats();
    assert_eq!(
        (s.entries, s.hits, s.misses, s.evictions, s.invalidations),
        (2, 2, 4, 2, 0)
    );
    assert!(s.planning_time.is_zero());
}

#[test]
fn session_variants_distinguish_budget_and_constant_layout() {
    use tensor_engine_runtime::{DeviceSession, PlanCache};
    let g: Graph = "(graph (per_row x Float32) (output (add x x)))"
        .parse()
        .unwrap();
    let ty = TensorDescriptor::new(DType::Float32, [2]);
    let resolved = g.resolve(std::slice::from_ref(&ty)).unwrap();
    let mut dev = Mock::default();
    let mut cache = PlanCache::with_capacity(3);
    for (budget, constant, hits) in [
        (64, false, 0),
        (128, false, 0),
        (64, true, 0),
        (64, false, 1),
        (64, true, 2),
    ] {
        let x = [1., 2., 3., 4.];
        let data = if constant { &x[..2] } else { &x[..] };
        let mut out = [0f32; 4];
        let mut session = DeviceSession::new(&mut dev);
        session.set_plan_cache(&mut cache);
        session
            .execute(
                &resolved,
                &[batch(data, 2, constant)],
                &[],
                &mut [TensorBatchOutput {
                    descriptor: ty.clone(),
                    rows: 2,
                    data: MutableBufferView::from_slice(&mut out),
                }],
                budget,
            )
            .unwrap();
        drop(session);
        assert_eq!(cache.hits(), hits);
        assert_eq!(
            out,
            if constant {
                [2., 4., 2., 4.]
            } else {
                [2., 4., 6., 8.]
            }
        );
    }
    cache.invalidate();
    assert_eq!((cache.stats().entries, cache.stats().invalidations), (0, 3));
}

#[test]
// The mock uses Rc internally. The loader exercises the production Arc API on one thread.
#[allow(clippy::arc_with_non_send_sync)]
fn calibrated_host_calls_load_shared_weights_only_on_gpu_demand() {
    use std::sync::Arc;
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};

    let g: Graph = "(graph (per_row x Float32) (shared w Float32 (1 1)) (output (matmul x w)))"
        .parse()
        .unwrap();
    let mut w = batch(&[3.], 1, true);
    w.descriptor.shape = vec![1, 1];
    let inputs = [batch(&[2.], 1, false), w];
    let types = inputs
        .iter()
        .map(|b| b.descriptor.clone())
        .collect::<Vec<_>>();
    let graph = g.resolve(&types).unwrap();
    let keys = [None, Some([1; 16])];

    for (cpu, gpu) in [(1, false), (100, true)] {
        let mut costs = CostModel::default();
        costs.operation(Operation::MatMul, (1, 1, 1), cpu, 5);
        costs.upload(4, 5);
        costs.download(4, 5);
        let mut device = Mock {
            matmul: true,
            ..Mock::default()
        };
        let mut session = DeviceSession::new(&mut device);
        session.set_cost_model(Some(Arc::new(costs)));
        let mut result = [0f32];
        let mut loads = 0;
        let mut loader = |device: &mut Mock, slot: usize, bytes: BufferView<'_>| {
            assert_eq!(slot, 1);
            loads += 1;
            Ok(Some((Arc::new(device.upload(bytes)?), bytes.byte_len())))
        };
        // SAFETY: the loader uploads the exact initialized input to this device.
        unsafe {
            session.execute_with_shared_loader(
                &graph,
                &inputs,
                &keys,
                &mut [TensorBatchOutput {
                    descriptor: types[0].clone(),
                    rows: 1,
                    data: MutableBufferView::from_slice(&mut result),
                }],
                64,
                vec![],
                Some(&mut loader),
            )
        }
        .unwrap();
        assert_eq!(result, [6.]);
        assert_eq!(loads, usize::from(gpu));
        let stats = session.resources();
        assert!(stats.cost_placed);
        assert_eq!(stats.cpu_steps, usize::from(!gpu));
        assert_eq!(stats.gpu_steps, usize::from(gpu));
        assert_eq!(stats.uploaded_bytes, if gpu { 8 } else { 0 });
        assert_eq!(stats.downloaded_bytes, if gpu { 4 } else { 0 });
        assert_eq!(session.cached_bytes(), 0);
    }
}
