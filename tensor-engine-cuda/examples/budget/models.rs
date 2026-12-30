//! Several models using one GPU in turn. A trial starts with no cached weights.
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::{Device as Cuda, GraphBuffer};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, DeviceOp, EvictionPolicy, ModelCache, execute};

const WIDTH: usize = 1024;
const W: usize = WIDTH * WIDTH * 4;
const TRACES: [(&str, [usize; 12]); 3] = [
    ("cycle", [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]),
    ("hot", [0, 0, 1, 2, 0, 0, 2, 3, 0, 0, 3, 1]),
    ("shift", [0, 0, 1, 2, 1, 2, 3, 3, 2, 1, 2, 1]),
];

mod weights;
pub use weights::{Sweep, run as run_weights};

struct Trace {
    gpu: Cuda,
    up: usize,
    down: usize,
    uploads: usize,
    downloads: usize,
    blocked_ns: u128,
}

impl Device for Trace {
    type Buffer = GraphBuffer;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        self.gpu.workspace(op)
    }
    fn upload(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
        self.up += data.byte_len();
        self.uploads += 1;
        let start = Instant::now();
        let buffer = Device::upload(&mut self.gpu, data)?;
        self.blocked_ns += start.elapsed().as_nanos();
        Ok(buffer)
    }
    fn download(&mut self, buffer: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
        self.down += data.len();
        self.downloads += 1;
        let start = Instant::now();
        self.gpu.download(buffer, data)?;
        self.blocked_ns += start.elapsed().as_nanos();
        Ok(())
    }
    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        self.gpu.compute(op, inputs)
    }
    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        self.gpu.enqueue(op, inputs)
    }
    fn finish(&mut self) -> Result<(), TensorError> {
        let start = Instant::now();
        self.gpu.finish()?;
        self.blocked_ns += start.elapsed().as_nanos();
        Ok(())
    }
}

fn output(data: &mut [f32]) -> TensorBatchOutput<'_> {
    TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, [WIDTH]),
        rows: data.len() / WIDTH,
        data: MutableBufferView::from_slice(data),
    }
}

impl Trace {
    fn new() -> Result<Self, TensorError> {
        Ok(Self {
            gpu: Cuda::new()?,
            up: 0,
            down: 0,
            uploads: 0,
            downloads: 0,
            blocked_ns: 0,
        })
    }
    fn reset(&mut self) {
        self.up = 0;
        self.down = 0;
        self.uploads = 0;
        self.downloads = 0;
        self.blocked_ns = 0;
    }
}

pub fn run() -> Result<(), TensorError> {
    let mut meter = Trace::new()?;
    let graph: Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))".parse()?;
    let x = TensorDescriptor::new(DType::Float32, [WIDTH]);
    let w = TensorDescriptor::new(DType::Float32, [WIDTH, WIDTH]);
    let resolved = graph.resolve(&[x.clone(), w.clone()])?;
    let mut seed = 42u32;
    let mut values = |size| {
        (0..size)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as f32 - 32768.) / 262144.
            })
            .collect::<Vec<_>>()
    };
    let weights: Vec<_> = (0..4).map(|_| values(WIDTH * WIDTH)).collect();
    println!(
        "rows,trace,policy,slots,budget_bytes,trial,hits,evictions,uploads,downloads,h2d_bytes,d2h_bytes,peak_bytes,cached_bytes,blocked_ns,elapsed_ns,max_error"
    );
    for rows in [1, 64, 256] {
        let data = values(rows * WIDTH);
        let io = 2 * size_of_val(data.as_slice());
        let inputs = weights
            .iter()
            .map(|matrix| {
                [
                    TensorBatch {
                        descriptor: x.clone(),
                        data: BufferView::from_slice(&data),
                        rows,
                        is_constant: false,
                    },
                    TensorBatch {
                        descriptor: w.clone(),
                        data: BufferView::from_slice(matrix),
                        rows,
                        is_constant: true,
                    },
                ]
            })
            .collect::<Vec<_>>();
        let mut expected = vec![vec![0.; data.len()]; 4];
        for (input, result) in inputs.iter().zip(&mut expected) {
            execute(&resolved, input, &mut [output(result)])?;
        }
        let mut actual = vec![0.; data.len()];
        let mut policies = [EvictionPolicy::Lru, EvictionPolicy::SecondChance];
        let mut sizes = [0, 1, 2, 3, 4];
        for trial in 0..=11 {
            sizes.rotate_left(1);
            policies.reverse();
            for slots in sizes {
                let budget = if slots == 0 { 0 } else { slots * W + io };
                for (name, trace) in TRACES {
                    for policy in policies {
                        if slots == 0 && policy == EvictionPolicy::SecondChance {
                            continue;
                        }
                        let mut pool = ModelCache::new(budget, policy);
                        let mut hits = 0;
                        let mut peak = 0;
                        let mut ns = 0;
                        let mut error = 0f32;
                        meter.reset();
                        for id in trace {
                            let keys = [None, Some([id as u8; 16])];
                            actual.fill(f32::NAN);
                            let mut out = [output(&mut actual)];
                            let start = Instant::now();
                            let (resources, available) = pool.with_session(
                                &mut meter,
                                id as u64,
                                W + io,
                                |session, available| {
                                    session.execute(
                                        &resolved,
                                        &inputs[id],
                                        &keys,
                                        &mut out,
                                        available,
                                    )?;
                                    Ok((session.resources(), available))
                                },
                            )?;
                            ns += start.elapsed().as_nanos();
                            hits += usize::from(resources.matched_weight_bytes == W);
                            peak = peak.max(budget - available + resources.peak_bytes);
                            assert!(peak <= budget && pool.bytes() <= budget);
                            for (&a, &b) in actual.iter().zip(&expected[id]) {
                                let delta = (a - b).abs();
                                assert!(delta <= 1e-5 * b.abs().max(1.), "{a} vs {b}");
                                error = error.max(delta);
                            }
                        }
                        if trial > 0 {
                            println!(
                                "{rows},{name},{policy:?},{slots},{budget},{trial},{hits},{},{},{},{},{},{peak},{},{},{ns},{error}",
                                pool.evictions(),
                                meter.uploads,
                                meter.downloads,
                                meter.up,
                                meter.down,
                                pool.bytes(),
                                meter.blocked_ns
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
