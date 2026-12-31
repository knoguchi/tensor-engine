//! Compare branch orders while verifying every GPU submission by value ID.
#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{io::BufRead, sync::Arc, time::Instant};
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
        TensorError,
    };
    use tensor_engine_cuda::{Device as Cuda, GraphBuffer};
    use tensor_engine_runtime::{CostModel, Device, DeviceOp, DeviceSession, Operation};

    struct Trace {
        gpu: Cuda,
        ids: Vec<usize>,
    }
    impl Device for Trace {
        type Buffer = GraphBuffer;
        fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
            self.gpu.workspace(op)
        }
        fn upload(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
            Device::upload(&mut self.gpu, data)
        }
        fn enqueue_input(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
            self.gpu.enqueue_input(data)
        }
        fn download(&mut self, b: &GraphBuffer, d: &mut [u8]) -> Result<(), TensorError> {
            self.gpu.download(b, d)
        }
        fn download_output(
            &mut self,
            b: &GraphBuffer,
            d: &mut MutableBufferView<'_>,
        ) -> Result<(), TensorError> {
            self.gpu.download_output(b, d)
        }
        fn compute(
            &mut self,
            op: &DeviceOp<'_>,
            inputs: &[&GraphBuffer],
        ) -> Result<GraphBuffer, TensorError> {
            self.ids.push(op.id.index());
            self.gpu.compute(op, inputs)
        }
        fn enqueue(
            &mut self,
            op: &DeviceOp<'_>,
            inputs: &[&GraphBuffer],
        ) -> Result<GraphBuffer, TensorError> {
            self.ids.push(op.id.index());
            self.gpu.enqueue(op, inputs)
        }
        fn finish(&mut self) -> Result<(), TensorError> {
            self.gpu.finish()
        }
    }
    let mut costs = CostModel::default();
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["upload", size, t] => costs.upload(size.parse()?, t.parse()?),
            ["download", size, t] => costs.download(size.parse()?, t.parse()?),
            [name, r, k, n, cpu, gpu] => {
                let kind = match *name {
                    "add" => Operation::Add,
                    "mul" => Operation::Mul,
                    "exp" => Operation::Exp,
                    "sum" => Operation::Sum,
                    "softmax" => Operation::Softmax,
                    "matmul" => Operation::MatMul,
                    _ => return Err("unknown cost operation".into()),
                };
                let shape = (r.parse()?, k.parse()?, n.parse()?);
                costs.operation(kind, shape, cpu.parse()?, gpu.parse()?);
            }
            _ => return Err("bad calibration".into()),
        }
    }
    let costs = Arc::new(costs);
    let mut trace = Trace {
        gpu: Cuda::new()?,
        ids: Vec::with_capacity(8),
    };
    println!(
        "graph,rows,k,n,budget,mode,trial,ns,h2d,d2h,evictions,spill,reload,peak,gpu_ids,gpu_order,base_ns,chosen_ns"
    );
    for (kind, body) in [
        ("fork", "(output a b (add h h))"),
        ("join", "(output (add (add a b) (add h h)))"),
        ("cross", "(output (add (add a h) b))"),
        ("fanout", "(output a b (mul y y) (add h h))"),
        (
            "chain",
            "(output (matmul (matmul (matmul a w) w) w) b (add h h))",
        ),
    ] {
        let graph: tensor_engine_ir::Graph = format!(
            "(graph (per_row x Float32) (shared w Float32)
                    (per_row y Float32) (per_row h Float32)
                (let* ((a (matmul x w)) (b (add y y))) {body}))"
        )
        .parse()?;
        for (rows, k, n) in [(256, 512, 512), (1024, 512, 2048), (4096, 512, 512)] {
            if kind == "chain" && k != n {
                continue;
            }
            let types = [vec![k], vec![k, n], vec![n], vec![n]]
                .map(|s| TensorDescriptor::new(DType::Float32, s));
            let g = graph.resolve(&types)?;
            let data = [rows * k, k * n, rows * n, rows * n].map(|size| {
                (0..size)
                    .map(|i| ((i * 13 % 31) as f32 - 15.) / 256.)
                    .collect::<Vec<_>>()
            });
            let inputs = std::array::from_fn::<_, 4, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows,
                is_constant: i == 1,
                data: BufferView::from_slice(&data[i]),
            });
            let bytes = rows * n * 4;
            let tight = (3 * bytes).max(4 * (rows * k + k * n + rows * n));
            let mut values = vec![vec![0f32; rows * n]; g.output_descriptors().len()];
            let mut reference = values.clone();
            for budget in [tight, tight + bytes, 128 << 20] {
                for trial in 0..24 {
                    let mut placement = None;
                    for offset in 0..3 {
                        let mode = (trial + offset) % 3;
                        let critical = mode == 2;
                        trace.ids.clear();
                        let mut session = DeviceSession::new(&mut trace);
                        session.set_branch_overlap(mode != 0);
                        session.set_host_inputs([3]);
                        if critical {
                            session.set_branch_cost_model(Some(costs.clone()));
                        }
                        for v in values.iter_mut() {
                            v.fill(f32::NAN);
                        }
                        let mut out = values
                            .iter_mut()
                            .map(|v| TensorBatchOutput {
                                descriptor: types[2].clone(),
                                rows,
                                data: MutableBufferView::from_slice(v),
                            })
                            .collect::<Vec<_>>();
                        let start = Instant::now();
                        session.execute(&g, &inputs, &[], &mut out, budget)?;
                        let ns = start.elapsed().as_nanos();
                        let s = session.resources();
                        assert!(s.peak_bytes <= budget);
                        if offset == 0 {
                            reference.clone_from(&values);
                        } else {
                            assert!(
                                values == reference,
                                "output mismatch {kind} {rows} {budget}"
                            );
                        }
                        let mut ids = session.device().ids.clone();
                        ids.sort_unstable();
                        assert_eq!(placement.get_or_insert_with(|| ids.clone()), &ids);
                        let (base, selected) = if critical {
                            s.branch_ns.expect("missing costs")
                        } else {
                            (0, 0)
                        };
                        assert!(selected <= base);
                        if trial >= 3 {
                            let submitted = session
                                .device()
                                .ids
                                .iter()
                                .map(usize::to_string)
                                .collect::<Vec<_>>()
                                .join("+");
                            let mask = ids
                                .iter()
                                .map(usize::to_string)
                                .collect::<Vec<_>>()
                                .join("+");
                            println!(
                                "{kind},{rows},{k},{n},{budget},{},{},{ns},{},{},{},{},{},{},{mask},{submitted},{base},{selected}",
                                ["graph", "legacy", "critical"][mode],
                                trial - 3,
                                s.uploaded_bytes,
                                s.downloaded_bytes,
                                s.evictions,
                                s.spill_bytes,
                                s.reload_bytes,
                                s.peak_bytes
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
