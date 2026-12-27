use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::Device as Cuda;
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Cardinality, GraphBuilder, ShapeConstraint, TensorType,
};
use tensor_engine_runtime::{Device, DeviceOp, execute, execute_on};

const WIDTH: usize = 1024;
const WARMUP: usize = 5;
const SAMPLES: usize = 31;

#[derive(Default)]
struct Counts {
    uploads: usize,
    downloads: usize,
    h2d: usize,
    d2h: usize,
    kernels: usize,
}

struct Meter {
    gpu: Cuda,
    counts: Counts,
}

impl Device for Meter {
    type Buffer = <Cuda as Device>::Buffer;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        self.gpu.workspace(op)
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        self.counts.uploads += 1;
        self.counts.h2d += data.byte_len();
        Device::upload(&mut self.gpu, data)
    }

    fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
        self.counts.downloads += 1;
        self.counts.d2h += data.len();
        self.gpu.download(buffer, data)
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.counts.kernels += 1;
        self.gpu.compute(op, inputs)
    }
}

pub fn run() -> Result<(), TensorError> {
    let mut meter = Meter {
        gpu: Cuda::new()?,
        counts: Counts::default(),
    };
    println!(
        "rows,budget_bytes,sample,gpu_ops,uploads,downloads,h2d_bytes,d2h_bytes,elapsed_ns,max_abs_error"
    );
    for rows in [1, 64, 1024] {
        measure(&mut meter, rows)?;
    }
    Ok(())
}

fn measure(meter: &mut Meter, rows: usize) -> Result<(), TensorError> {
    let mut g = GraphBuilder::new();
    let mut seed = 42_u32;
    let mut values = Vec::new();
    let mut ids = Vec::new();
    for shared in [false, true, false, true] {
        let n = if shared { WIDTH } else { rows };
        let data: Vec<_> = (0..n * WIDTH)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as f32 - 32768.) / 262144.
            })
            .collect();
        values.push(data);
        ids.push(g.input(
            TensorType {
                dtype: DType::Float32,
                shape: ShapeConstraint::Unknown,
            },
            if shared {
                Cardinality::Shared
            } else {
                Cardinality::PerRow
            },
        ));
    }
    let a = g.matmul(ids[0], ids[1])?;
    let b = g.matmul(ids[2], ids[3])?;
    // Keep a live across the second product to expose a spill and reload.
    let c = g.binary(Mul, b, b)?;
    let d = g.binary(Mul, a, a)?;
    let sum = g.binary(Add, c, d)?;
    let graph = g.finish([sum])?;
    let inputs: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(i, data)| {
            let shared = i % 2 == 1;
            TensorBatch {
                descriptor: if shared {
                    TensorDescriptor::new(DType::Float32, [WIDTH, WIDTH])
                } else {
                    TensorDescriptor::new(DType::Float32, [WIDTH])
                },
                data: BufferView::from_slice(data),
                rows,
                is_constant: shared,
            }
        })
        .collect();
    let types: Vec<_> = inputs.iter().map(|i| i.descriptor.clone()).collect();
    let resolved = graph.resolve(&types)?;
    fn output(data: &mut [f32], rows: usize) -> TensorBatchOutput<'_> {
        TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [WIDTH]),
            rows,
            data: MutableBufferView::from_slice(data),
        }
    }
    let mut expected = vec![0f32; rows * WIDTH];
    execute(&resolved, &inputs, &mut [output(&mut expected, rows)])?;
    let mut actual = vec![0f32; expected.len()];
    let t = size_of_val(actual.as_slice());
    let w = WIDTH * WIDTH * size_of::<f32>();
    let mut budgets = vec![0, 2 * t, 3 * t, w + 2 * t, w + 3 * t, 64 * 1024 * 1024];
    budgets.dedup();
    for round in 0..WARMUP + SAMPLES {
        budgets.rotate_left(1);
        for &budget in &budgets {
            actual.fill(f32::NAN);
            let mut outputs = [output(&mut actual, rows)];
            meter.counts = Counts::default();
            let start = Instant::now();
            execute_on(&resolved, &inputs, &mut outputs, meter, budget)?;
            let ns = start.elapsed().as_nanos();
            let mut max_error = 0f32;
            for (&cpu, &gpu) in expected.iter().zip(&actual) {
                let error = (cpu - gpu).abs();
                assert!(
                    error <= 1e-5 * cpu.abs().max(1.),
                    "rows={rows} budget={budget} CPU={cpu} GPU={gpu}"
                );
                max_error = max_error.max(error);
            }
            if round >= WARMUP {
                let s = &meter.counts;
                println!(
                    "{rows},{budget},{},{},{},{},{},{},{ns},{max_error}",
                    round - WARMUP + 1,
                    s.kernels,
                    s.uploads,
                    s.downloads,
                    s.h2d,
                    s.d2h
                );
            }
        }
    }
    Ok(())
}
