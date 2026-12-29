use std::{io::BufRead, sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::{Device as Cuda, GraphBuffer};
use tensor_engine_ir::{BinaryOp, Cardinality, GraphBuilder, ShapeConstraint, TensorType, UnaryOp};
use tensor_engine_runtime::{CostModel, Device, DeviceOp, DeviceSession, Operation};

#[derive(Clone, Copy, Default)]
struct Counts {
    up: usize,
    down: usize,
    kernels: usize,
}
struct Measured {
    gpu: Cuda,
    counts: Counts,
}
impl Device for Measured {
    type Buffer = GraphBuffer;
    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        self.gpu.workspace(op)
    }
    fn upload(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
        self.counts.up += data.byte_len();
        Device::upload(&mut self.gpu, data)
    }
    fn download(&mut self, b: &GraphBuffer, dst: &mut [u8]) -> Result<(), TensorError> {
        self.counts.down += dst.len();
        self.gpu.download(b, dst)
    }
    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        self.counts.kernels += 1;
        self.gpu.compute(op, inputs)
    }
    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        self.counts.kernels += 1;
        self.gpu.enqueue(op, inputs)
    }
    fn finish(&mut self) -> Result<(), TensorError> {
        self.gpu.finish()
    }
}

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + i / 13 + seed) % 127) as f32 - 63.) / 128.)
        .collect()
}

fn case(
    device: &mut Measured,
    model: &Arc<CostModel>,
    limit: usize,
    name: &str,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<(), TensorError> {
    let mut b = GraphBuilder::new();
    let ty = || TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Unknown,
    };
    let x = b.input(ty(), Cardinality::PerRow);
    let d = TensorDescriptor::new(DType::Float32, [k]);
    let mut descriptors = vec![d.clone()];
    let mut values = vec![data(rows * k, 1)];
    let mut keys = vec![None];
    let product = name.starts_with("matmul");
    let mut stages = 1;
    let id = match name {
        "exp" => b.unary(UnaryOp::Exp, x)?,
        "softmax" => b.softmax(x)?,
        "sum" => b.reduce_sum(x, 0)?,
        "matmul" | "matmul_warm" | "matmul_chain" => {
            let w = b.input(ty(), Cardinality::Shared);
            descriptors.push(TensorDescriptor::new(DType::Float32, [k, n]));
            values.push(data(k * n, 17));
            keys.push((name != "matmul").then_some([1; 16]));
            let y = b.matmul(x, w)?;
            if name == "matmul_chain" {
                stages = 3;
                let z = b.binary(BinaryOp::Mul, y, y)?;
                b.softmax(z)?
            } else {
                y
            }
        }
        "fork_mul" | "fork_exp" => {
            let y = b.input(ty(), Cardinality::PerRow);
            let z = b.input(ty(), Cardinality::PerRow);
            descriptors.extend([d.clone(), d]);
            values.extend([data(rows * k, 17), data(rows * k, 29)]);
            keys.extend([None, None]);
            let left = b.softmax(x)?;
            let middle = if name == "fork_mul" {
                b.binary(BinaryOp::Mul, y, y)?
            } else {
                b.unary(UnaryOp::Exp, y)?
            };
            let right = b.softmax(z)?;
            let outer = b.binary(BinaryOp::Add, left, right)?;
            let merged = b.binary(BinaryOp::Add, outer, middle)?;
            stages = 6;
            b.softmax(merged)?
        }
        "add" | "mul" | "add_softmax" => {
            let y = b.input(ty(), Cardinality::PerRow);
            descriptors.push(d);
            values.push(data(rows * k, 17));
            keys.push(None);
            let z = b.binary(
                if name == "mul" {
                    BinaryOp::Mul
                } else {
                    BinaryOp::Add
                },
                x,
                y,
            )?;
            if name == "add_softmax" {
                stages = 2;
                b.softmax(z)?
            } else {
                z
            }
        }
        _ => unreachable!(),
    };
    let ir = b.finish([id])?;
    let graph = ir.resolve(&descriptors)?;
    let inputs: Vec<_> = descriptors
        .iter()
        .zip(&values)
        .enumerate()
        .map(|(i, (d, v))| TensorBatch {
            descriptor: d.clone(),
            rows,
            data: BufferView::from_slice(v),
            is_constant: product && i == 1,
        })
        .collect();
    let out = &graph.output_descriptors()[0];
    let mut actual = vec![0f32; out.byte_size(rows)? / 4];
    let mut reference = Vec::new();
    let sweep = std::env::var("TE_PLACEMENT_SWEEP").ok();
    for (mode, budget) in [
        ("cpu", 0),
        ("gpu", usize::MAX),
        ("legacy", limit),
        ("cost", limit),
    ] {
        if sweep.is_some() && matches!(mode, "gpu" | "legacy") {
            continue;
        }

        // The additional budget reuses the saved budget-independent controls.
        if limit != 16 << 20 && mode == "gpu" {
            continue;
        }
        let mut session = DeviceSession::new(device);
        let trials = if sweep.as_deref() == Some("peak") {
            4
        } else {
            14
        };
        for i in 0..trials {
            // Preload eligible immutable weights identically before warm trials.
            if i == 1 && mode == "cost" {
                session.set_cost_model(Some(model.clone()));
            }
            let mut outputs = [TensorBatchOutput {
                descriptor: out.clone(),
                rows,
                data: MutableBufferView::from_slice(&mut actual),
            }];
            let before = session.device().counts;
            let t = Instant::now();
            session.execute(&graph, &inputs, &keys, &mut outputs, budget)?;
            let elapsed = t.elapsed().as_nanos();
            let after = session.device().counts;
            let kernels = after.kernels - before.kernels;
            if mode == "gpu" {
                assert_eq!(kernels, stages);
            }
            if reference.is_empty() {
                reference = actual.clone();
            }
            let mut error = 0f32;
            for (&a, &b) in reference.iter().zip(&actual) {
                assert!(
                    (a - b).abs() <= 1e-4 * (1. + a.abs()),
                    "{name} {mode} {rows} {k} {n} {a} vs {b}"
                );
                error = error.max((a - b).abs());
            }
            if (sweep.is_some() || limit != 16 << 20) && mode == "cpu" {
                break;
            }
            if i >= 3 {
                let stats = session.resources();
                assert!(stats.peak_bytes <= budget);
                let extra = if sweep.is_some() {
                    format!(
                        ",{},{},{},{}",
                        stats.peak_bytes, stats.evictions, stats.spill_bytes, stats.reload_bytes
                    )
                } else {
                    String::new()
                };
                println!(
                    "{name},{rows},{k},{n},{mode},{},{elapsed},{},{},{kernels},{stages},{error}{extra}",
                    i - 3,
                    after.up - before.up,
                    after.down - before.down
                );
            }
        }
    }
    Ok(())
}

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mib = std::env::args()
        .nth(1)
        .map_or(Ok(16), |v| v.parse::<usize>())?;
    let limit = mib.checked_mul(1 << 20).ok_or("invalid budget")?;
    let mut costs = CostModel::default();
    let mut cases = Vec::new();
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
                cases.push((name.to_string(), shape));
            }
            _ => return Err("invalid calibration row".into()),
        }
    }
    assert_eq!(cases.len(), 114);
    let model = Arc::new(costs);
    let mut device = Measured {
        gpu: Cuda::new()?,
        counts: Counts::default(),
    };
    let sweep = std::env::var("TE_PLACEMENT_SWEEP").ok();
    let suffix = if sweep.is_some() {
        ",peak_bytes,evictions,spill_bytes,reload_bytes"
    } else {
        ""
    };
    println!(
        "op,rows,k,n,mode,sample,elapsed_ns,h2d_bytes,d2h_bytes,gpu_ops,stages,max_abs_error{suffix}"
    );
    if sweep.as_deref() == Some("fork") {
        for rows in [256, 1024, 4096] {
            for name in ["fork_mul", "fork_exp"] {
                case(&mut device, &model, limit, name, rows, 512, 512)?;
            }
        }
        return Ok(());
    }
    for (name, (r, k, n)) in cases {
        case(&mut device, &model, limit, &name, r, k, n)?;
        if name == "matmul" && k == 512 && n == 512 {
            for chain in ["matmul_warm", "matmul_chain", "add_softmax"] {
                case(&mut device, &model, limit, chain, r, k, n)?;
            }
        }
    }
    Ok(())
}
