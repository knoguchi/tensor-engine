//! Ordered CUDA graphs on one stream. Run with --include-ignored on hardware.
#![cfg(target_os = "linux")]
use std::{cell::Cell, rc::Rc, sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor, TensorError,
    memory::{self, Space},
};
use tensor_engine_cuda::{Device as Gpu, GraphBuffer};
use tensor_engine_runtime::{Device, DeviceOp, EvictionPolicy, ModelRequest, ResidentPipeline};

const LIMIT: usize = 256 << 20;
const ADD: &str = "(graph (per_row x Float32) (output (add x x)))";

fn input<'a>(shape: &[usize], data: &'a [f32]) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(data),
        rows: 1,
        is_constant: false,
    }
}

// Force the pre-queue behavior through the same DeviceSession branch,
// timing just the actual CUDA finish calls. The workload uses only
// resident operands and a single dense operation per graph.
struct Timed {
    gpu: Gpu,
    queued: bool,
    waits: Rc<Cell<(usize, u128)>>,
}
impl Device for Timed {
    type Buffer = GraphBuffer;
    fn supports_resident_queue(&self) -> bool {
        self.queued && self.gpu.supports_resident_queue()
    }
    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        self.gpu.workspace(op)
    }
    fn upload(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
        Device::upload(&mut self.gpu, data)
    }
    fn download(&mut self, b: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
        self.gpu.download(b, data)
    }
    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        args: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        self.gpu.compute(op, args)
    }
    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        args: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        self.gpu.enqueue(op, args)
    }
    fn finish(&mut self) -> Result<(), TensorError> {
        let (n, ns) = self.waits.get();
        let start = Instant::now();
        let result = self.gpu.finish();
        self.waits.set((n + 1, ns + start.elapsed().as_nanos()));
        result
    }
}

#[test]
#[ignore = "CUDA chain benchmark"]
fn measure_chains() {
    for [h, w] in [[64, 64], [257, 129], [1024, 1024], [4096, 4096]] {
        let values: Vec<_> = (0..h * w).map(|i| (i % 251) as f32 - 125.).collect();
        let args = [input(&[h, w], &[])];
        for depth in [1, 2, 4, 8, 16, 32] {
            let mut modes = [false, true];
            if std::env::var_os("TE_QUEUE_FIRST").is_some() {
                modes.reverse();
            }
            for queued in modes {
                let mut gpu = Gpu::new().unwrap();
                assert!(gpu.supports_resident_queue());
                let first =
                    Arc::new(Device::upload(&mut gpu, BufferView::from_slice(&values)).unwrap());
                let _input = memory::hold(Space::Device, values.len() * 4);
                let waits = Rc::new(Cell::new((0, 0)));
                let mut pipe = ResidentPipeline::new(
                    Timed {
                        gpu,
                        queued,
                        waits: waits.clone(),
                    },
                    LIMIT,
                    EvictionPolicy::Lru,
                    1,
                );
                for trial in 0..24 {
                    let graphs: Vec<_> = (0..depth).map(|_| ADD.parse().unwrap()).collect();
                    let mut x = first.clone();
                    let mut up = 0;
                    let mut down = 0;
                    let mut previous = None;
                    waits.set((0, 0));
                    memory::reset_peaks();
                    let begin = Instant::now();
                    for graph in graphs {
                        let mut out = pipe
                            .submit(1, graph, &args, &[Some(x)], &[], 1, LIMIT)
                            .unwrap();
                        up += out.resources.uploaded_bytes;
                        down += out.resources.downloaded_bytes;
                        x = out.buffers.pop().unwrap();
                        // The session tracks its new allocation during submit.
                        // Hold the exported intermediate until the next submit.
                        drop(previous.take());
                        previous = Some(memory::hold(Space::Device, values.len() * 4));
                    }
                    pipe.finish().unwrap();
                    let elapsed = begin.elapsed().as_nanos();
                    let (calls, wait) = waits.get();
                    assert_eq!(calls, if queued { 1 } else { depth });
                    assert_eq!((up, down), (0, 0));
                    let peak = memory::peak(Space::Device);
                    if trial >= 3 {
                        println!(
                            "chain,{queued},{h},{w},{depth},{trial},{elapsed},{calls},{wait},{up},{down},{peak}"
                        );
                    }
                    if trial == 23 {
                        let mut result = vec![0f32; h * w];
                        pipe.download_output(&x, &mut MutableBufferView::from_slice(&mut result))
                            .unwrap();
                        let scale = 2f32.powi(depth as i32);
                        assert!(values.iter().zip(&result).all(|(x, y)| x * scale == *y));
                    }
                }
            }
        }
    }
}

fn pipe() -> ResidentPipeline<Gpu> {
    let gpu = Gpu::new().unwrap();
    assert!(gpu.supports_resident_queue());
    ResidentPipeline::new(gpu, LIMIT, EvictionPolicy::Lru, 4)
}

#[test]
#[ignore = "CUDA hardware"]
fn borrowed_inputs_and_drop_are_safe() {
    let mut pipe = pipe();
    let mut data = [1f32; 1024];
    let mut results = vec![];
    for i in 1..=19 {
        data.fill(i as f32);
        let mut out = pipe
            .submit(
                1,
                ADD.parse().unwrap(),
                &[input(&[1024], &data)],
                &[None],
                &[],
                1,
                LIMIT,
            )
            .unwrap();
        results.push(out.buffers.pop().unwrap());
        data.fill(-1.);
    }
    drop(pipe);
    for (i, b) in results.iter().enumerate() {
        let mut data = [0u8; 4096];
        b.read(&mut data).unwrap();
        assert!(
            data.as_chunks::<4>()
                .0
                .iter()
                .all(|x| f32::from_ne_bytes(*x) == 2. * (i + 1) as f32)
        );
    }
}

#[test]
#[ignore = "CUDA hardware"]
fn deferred_index_error_rejects_consumers_and_recovers() {
    let mut p = pipe();
    let source = [1., 3., 7.];
    for id in [9u32, 1] {
        let ids = [id];
        let index = TensorBatch {
            descriptor: TensorDescriptor::new(DType::UInt32, [1]),
            data: BufferView::from_slice(&ids),
            rows: 1,
            is_constant: false,
        };
        let a = p
            .submit(
                1,
                "(graph (per_row x Float32) (per_row i UInt32) (output (gather x i 0)))"
                    .parse()
                    .unwrap(),
                &[input(&[3], &source), index],
                &[None, None],
                &[],
                1,
                LIMIT,
            )
            .unwrap();
        let b = p
            .submit(
                2,
                ADD.parse().unwrap(),
                &[input(&[1], &[])],
                &[Some(a.buffers[0].clone())],
                &[],
                1,
                LIMIT,
            )
            .unwrap();
        drop(a);
        let mut data = [-1f32];
        let result =
            p.download_output(&b.buffers[0], &mut MutableBufferView::from_slice(&mut data));
        if id == 9 {
            assert_eq!(result.unwrap_err().code(), ErrorCode::IndexOutOfRange);
            assert_eq!(data, [-1.]);
            p.finish().unwrap();
        } else {
            result.unwrap();
            assert_eq!(data, [6.]);
        }
    }
}

#[test]
#[ignore = "CUDA hardware"]
fn cancel_and_retry_after_submission() {
    let mut p = pipe();
    for cancel in [true, false] {
        let request = ModelRequest::default();
        let result = p.run_cancellable(&request, |chain| {
            let mut w = input(&[1], &[2.]);
            w.is_constant = true;
            let first = chain.submit(
                1,
                "(graph (per_row x Float32) (shared w Float32) (output (add x w)))"
                    .parse()
                    .unwrap(),
                &[input(&[1], &[1.]), w],
                &[None, None],
                &[None, Some([7; 16])],
                1,
                64,
            )?;
            if cancel {
                assert!(request.cancel());
            }
            chain.submit(
                2,
                ADD.parse().unwrap(),
                &[input(&[1], &[])],
                &[Some(first.buffers[0].clone())],
                &[],
                1,
                64,
            )
        });
        if cancel {
            assert_eq!(result.err().unwrap().code(), ErrorCode::Cancelled);
            assert_eq!(p.cached_bytes(), 0);
        } else {
            let mut data = [0f32];
            p.download_output(
                &result.unwrap().buffers[0],
                &mut MutableBufferView::from_slice(&mut data),
            )
            .unwrap();
            assert_eq!(data, [6.]);
            assert_eq!(p.cached_bytes(), 4);
        }
    }
    p.submit(
        2,
        ADD.parse().unwrap(),
        &[input(&[1], &[1.])],
        &[None],
        &[],
        1,
        64,
    )
    .unwrap();
    assert!(
        p.submit(3, ADD.parse().unwrap(), &[], &[], &[], 1, 64)
            .is_err()
    );
    assert_eq!(p.cached_bytes(), 0);
    p.finish().unwrap();
}
