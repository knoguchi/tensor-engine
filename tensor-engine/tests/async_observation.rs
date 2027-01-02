//! Compare a blocking decision boundary and observation with a speculative GEMM.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
#![allow(clippy::arc_with_non_send_sync)]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor, TensorError,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{
    Device, EvictionPolicy, ModelRequest, ResidentChain, ResidentPipeline,
};

type Buffer = <Gpu as Device>::Buffer;
const BUDGET: usize = 64 << 20;

struct Case {
    dims: [usize; 3],
    x: Vec<f32>,
    w: Vec<f32>,
    expected: Vec<f32>,
}

impl Case {
    fn new([m, k, n]: [usize; 3]) -> Self {
        // Small dyadic values keep all partial sums exact in Float32.
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + i / 17) % 47) as i32 - 23) as f32 / 32.)
            .collect();
        let w: Vec<f32> = (0..k * n)
            .map(|i| (((i * 23 + i / 11) % 59) as i32 - 29) as f32 / 32.)
            .collect();
        let mut expected = vec![0.; m * n];
        for (row, out) in expected.chunks_exact_mut(n).enumerate() {
            for (j, weight) in w.chunks_exact(n).enumerate() {
                let y = x[row * k + j] * 2.;
                for (z, &b) in out.iter_mut().zip(weight) {
                    *z += y * b;
                }
            }
        }
        Self {
            dims: [m, k, n],
            x,
            w,
            expected,
        }
    }
}

struct Trial {
    pipeline: ResidentPipeline<Gpu>,
    x: Arc<Buffer>,
    w: Arc<Buffer>,
    producer: String,
    check: Vec<u8>,
    overlap: bool,
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Decision {
    Accept,
    Reject,
    Cancel,
}

fn arg(shape: [usize; 2], is_constant: bool) -> TensorBatch<'static> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(&[] as &[f32]),
        rows: 1,
        is_constant,
    }
}

impl Trial {
    fn new(case: &Case, count: usize, overlap: bool) -> Self {
        let mut gpu = Gpu::new().unwrap();
        let x = Arc::new(Device::upload(&mut gpu, BufferView::from_slice(&case.x)).unwrap());
        let w = Arc::new(Device::upload(&mut gpu, BufferView::from_slice(&case.w)).unwrap());
        gpu.finish().unwrap();
        let len = case.x.len();
        let first = (len - count) / 2;
        let check = case.x[first..first + count]
            .iter()
            .flat_map(|v| (v * 2.).to_ne_bytes())
            .collect();
        let producer = format!(
            "(graph (per_row x Float32)
          (let* ((y (add x x))) (output y (slice (reshape y {len}) 0 {first} {count}))))"
        );
        Self {
            pipeline: ResidentPipeline::with_shared_budget(gpu, BUDGET, EvictionPolicy::Lru, 2),
            x,
            w,
            producer,
            check,
            overlap,
        }
    }

    fn attempt(&mut self, case: &Case, decision: Decision) -> Result<[u128; 3], TensorError> {
        let [m, k, n] = case.dims;
        let producer = self.producer.parse::<Graph>().unwrap();
        let product = "(graph (per_row y Float32) (shared w Float32) (output (matmul y w)))"
            .parse::<Graph>()
            .unwrap();
        let args = [arg([m, k], false), arg([k, n], true)];
        let request = ModelRequest::default();
        let mut submitted = false;
        let mut checked = false;
        let start = Instant::now();
        let result = self.pipeline.run_cancellable(&request, |chain| {
            let first = chain.submit(
                1,
                producer,
                &args[..1],
                &[Some(self.x.clone())],
                &[],
                1,
                BUDGET,
            )?;
            let speculate = |chain: &mut ResidentChain<'_, Gpu>| {
                let out = chain.submit(
                    2,
                    product,
                    &args,
                    &[Some(first.buffers[0].clone()), Some(self.w.clone())],
                    &[],
                    1,
                    BUDGET,
                )?;
                submitted = true;
                if decision == Decision::Cancel {
                    assert!(request.cancel());
                }
                Ok(out)
            };
            let validate = |bytes: &[u8]| {
                checked = true;
                assert!(bytes == self.check, "observed slice differs from CPU");
                if decision == Decision::Reject {
                    return Err(TensorError::new(
                        ErrorCode::InvalidBuffer,
                        "decision rejected",
                    ));
                }
                Ok(())
            };
            let (out, wait) = if self.overlap {
                chain.observe(&first.buffers[1], speculate, validate)?
            } else {
                let wait = chain.observe_sync(&first.buffers[1], validate)?;
                (speculate(chain)?, wait)
            };
            drop(first);
            Ok((out, wait, Instant::now()))
        });
        let end = Instant::now();
        assert!(submitted);
        assert_eq!(checked, decision != Decision::Cancel);
        let (out, wait, drain) = result?;
        let mut actual = vec![f32::NAN; case.expected.len()];
        self.pipeline.download_output(
            &out.buffers[0],
            &mut MutableBufferView::from_slice(&mut actual),
        )?;
        assert!(actual == case.expected, "product differs from CPU");
        Ok([
            (end - start).as_nanos(),
            wait.as_nanos(),
            (end - drain).as_nanos(),
        ])
    }

    fn verify_snapshot(&mut self, case: &Case) {
        let memory = self.pipeline.memory().unwrap();
        assert_eq!(
            (memory.pending_bytes, memory.live_bytes, memory.allocations),
            (0, 4 * (case.x.len() + case.w.len()), 2)
        );
        for (b, expected) in [(&self.x, &case.x), (&self.w, &case.w)] {
            let mut actual = vec![f32::NAN; expected.len()];
            self.pipeline
                .download_output(b, &mut MutableBufferView::from_slice(&mut actual))
                .unwrap();
            assert!(&actual == expected, "retry snapshot changed");
        }
    }
}

#[test]
#[ignore = "requires a physical GPU"]
fn measure_observations() {
    for dims in [[64, 64, 64], [512, 256, 256], [1024, 1024, 256]] {
        let case = Case::new(dims);
        let [m, k, n] = dims;
        for count in [1, m * k / 16, m * k] {
            let mut runs = [false, true].map(|overlap| Trial::new(&case, count, overlap));
            for trial in 0..24 {
                for index in [trial % 2, 1 - trial % 2] {
                    let run = &mut runs[index];
                    let [total, wait, drain] = run.attempt(&case, Decision::Accept).unwrap();
                    let memory = run.pipeline.memory().unwrap();
                    assert_eq!(memory.pending_bytes, 0);
                    if trial >= 4 {
                        println!(
                            "observe262,{m},{k},{n},{},{},{},{total},{wait},{drain},{},0",
                            count * 4,
                            run.overlap,
                            trial - 4,
                            memory.peak_bytes
                        );
                    }
                }
            }
            for run in &mut runs {
                run.verify_snapshot(&case);
            }
            let run = &mut runs[1];
            for (decision, code) in [
                (Decision::Reject, ErrorCode::InvalidBuffer),
                (Decision::Cancel, ErrorCode::Cancelled),
            ] {
                assert_eq!(run.attempt(&case, decision).unwrap_err().code(), code);
                run.verify_snapshot(&case);
                run.attempt(&case, Decision::Accept).unwrap();
                run.verify_snapshot(&case);
            }
            println!("recovery262,{m},{k},{n},{},1,1,2,0", count * 4);
        }
    }
}
