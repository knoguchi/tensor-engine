//! Compare revisions with branch overlap enabled, including planning and exports.
#[cfg(target_os = "linux")]
use tensor_engine_core::{BufferView, MutableBufferView, TensorError};
#[cfg(target_os = "linux")]
use tensor_engine_runtime::{Device as Backend, DeviceOp};

#[cfg(target_os = "linux")]
struct Meter {
    gpu: tensor_engine_cuda::Device,
    up: usize,
    down: usize,
}

// Per-op profiling serializes the queue. Count payloads at the backend boundary instead.
#[cfg(target_os = "linux")]
impl Backend for Meter {
    type Buffer = tensor_engine_cuda::GraphBuffer;
    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        self.gpu.workspace(op)
    }
    fn converts_matrices(&self) -> bool {
        self.gpu.converts_matrices()
    }
    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        self.up += data.byte_len();
        Backend::upload(&mut self.gpu, data)
    }
    fn enqueue_input(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        self.up += data.byte_len();
        Backend::enqueue_input(&mut self.gpu, data)
    }
    fn download(&mut self, b: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
        self.down += data.len();
        Backend::download(&mut self.gpu, b, data)
    }
    fn download_output(
        &mut self,
        b: &Self::Buffer,
        data: &mut MutableBufferView<'_>,
    ) -> Result<(), TensorError> {
        self.down += data.byte_len();
        Backend::download_output(&mut self.gpu, b, data)
    }
    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        Backend::compute(&mut self.gpu, op, inputs)
    }
    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        Backend::enqueue(&mut self.gpu, op, inputs)
    }
    fn finish(&mut self) -> Result<(), TensorError> {
        Backend::finish(&mut self.gpu)
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{DType, TensorBatch, TensorBatchOutput, TensorDescriptor};
    use tensor_engine_runtime::{DeviceSession, execute};
    let mut device = Meter {
        gpu: tensor_engine_cuda::Device::new()?,
        up: 0,
        down: 0,
    };
    let graph: tensor_engine_ir::Graph = "(graph (per_row x Float32) (shared u Float32)
(per_row y Float32) (per_row z Float32) (shared v Float32)
(let* ((host (matmul x u)) (a (matmul y v)) (b (matmul z v))
(c (reduce_sum a 0)) (d (reduce_sum b 0))) (output host (add c d))))"
        .parse()?;
    println!(
        "rows,k,n,budget,trial,elapsed_ns,h2d,d2h,evictions,spill,reload,peak,matched,max_error"
    );
    for (k, n) in [(256, 256), (2048, 512)] {
        let types = [vec![64], vec![64, n], vec![k], vec![k], vec![k, n]]
            .map(|s| TensorDescriptor::new(DType::Float32, s));
        let resolved = graph.resolve(&types)?;
        for rows in [16, 64, 256, 512] {
            let values = [rows * 64, 64 * n, rows * k, rows * k, k * n]
                .into_iter()
                .enumerate()
                .map(|(j, len)| {
                    (0..len)
                        .map(|i| (((i * 31 + j * 7) % 13) as f32 - 6.) / 128.)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let inputs = std::array::from_fn::<_, 5, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows,
                is_constant: i == 1 || i == 4,
                data: BufferView::from_slice(&values[i]),
            });
            let mut result = [vec![0f32; rows * n], vec![0f32; rows]];
            let mut reference = result.clone();
            let mut expected: Vec<_> = reference
                .iter_mut()
                .enumerate()
                .map(|(i, r)| TensorBatchOutput {
                    descriptor: resolved.output_descriptors()[i].clone(),
                    rows,
                    data: MutableBufferView::from_slice(r),
                })
                .collect();
            execute(&resolved, &inputs, &mut expected)?;
            let one = 4 * (k * n + rows * (k + n));
            for budget in [one, one + 4 * rows, one + 4 * rows * n, 128 << 20] {
                let mut session = DeviceSession::new(&mut device);
                session.set_host_inputs([1]);
                session.set_branch_overlap(true);
                let keys = [None, None, None, None, Some([1; 16])];
                for trial in 0..25 {
                    for r in &mut result {
                        r.fill(f32::NAN);
                    }
                    let mut out: Vec<_> = result
                        .iter_mut()
                        .enumerate()
                        .map(|(i, r)| TensorBatchOutput {
                            descriptor: resolved.output_descriptors()[i].clone(),
                            rows,
                            data: MutableBufferView::from_slice(r),
                        })
                        .collect();
                    let (up, down) = (session.device().up, session.device().down);
                    let start = Instant::now();
                    session.execute(&resolved, &inputs, &keys, &mut out, budget)?;
                    let ns = start.elapsed().as_nanos();
                    let s = session.resources();
                    assert!(s.peak_bytes <= budget);
                    let mut error = 0f32;
                    for (a, b) in result.iter().flatten().zip(reference.iter().flatten()) {
                        let delta = (a - b).abs();
                        assert!(delta <= 1e-5 * b.abs().max(1.));
                        error = error.max(delta);
                    }
                    if trial >= 4 {
                        println!(
                            "{rows},{k},{n},{budget},{trial},{ns},{},{},{},{},{},{},{},{error}",
                            session.device().up - up,
                            session.device().down - down,
                            s.evictions,
                            s.spill_bytes,
                            s.reload_bytes,
                            s.peak_bytes,
                            s.matched_weight_bytes
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
