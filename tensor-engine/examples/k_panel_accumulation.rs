//! Compare host and resident accumulation using the same K panel plan.
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
mod bench {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, Element, Encoding, MutableBufferView, Q8Block, TensorBatch,
        TensorBatchOutput, TensorDescriptor, TensorError,
    };
    use tensor_engine_ir::ResolvedGraph;
    use tensor_engine_runtime::{Device, DeviceOp, DeviceResources, DeviceSession};

    const TRIALS: usize = 5;

    // Delegate the ordinary backend path. Declining only the three merge
    // hooks reproduces host accumulation on either accelerator.
    struct Panels<D> {
        device: D,
        resident: bool,
        additions: usize,
    }

    impl<D: Device> Device for Panels<D> {
        type Buffer = D::Buffer;

        fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
            self.device.workspace(op)
        }

        fn converts_matrices(&self) -> bool {
            self.device.converts_matrices()
        }

        fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
            self.device.upload(data)
        }

        fn upload_panel(
            &mut self,
            previous: Option<Self::Buffer>,
            data: BufferView<'_>,
        ) -> Result<Self::Buffer, TensorError> {
            self.device.upload_panel(previous, data)
        }

        fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
            self.device.download(buffer, data)
        }

        fn compute(
            &mut self,
            op: &DeviceOp<'_>,
            inputs: &[&Self::Buffer],
        ) -> Result<Self::Buffer, TensorError> {
            self.device.compute(op, inputs)
        }

        fn accumulate_matmul(
            &mut self,
            shape: (usize, usize, usize),
            a: &Self::Buffer,
            b: &Self::Buffer,
            out: &mut Self::Buffer,
        ) -> Result<bool, TensorError> {
            let added = self.resident && self.device.accumulate_matmul(shape, a, b, out)?;
            self.additions += usize::from(added);
            Ok(added)
        }

        fn accumulate_matmul_f64(
            &mut self,
            shape: (usize, usize, usize),
            a: &Self::Buffer,
            b: &Self::Buffer,
            out: &mut Self::Buffer,
        ) -> Result<bool, TensorError> {
            let added = self.resident && self.device.accumulate_matmul_f64(shape, a, b, out)?;
            self.additions += usize::from(added);
            Ok(added)
        }

        fn accumulate_quantized(
            &mut self,
            op: &DeviceOp<'_>,
            a: &Self::Buffer,
            b: &Self::Buffer,
            out: &mut Self::Buffer,
        ) -> Result<bool, TensorError> {
            let added = self.resident && self.device.accumulate_quantized(op, a, b, out)?;
            self.additions += usize::from(added);
            Ok(added)
        }

        fn finish(&mut self) -> Result<(), TensorError> {
            self.device.finish()
        }
    }

    #[derive(Clone, Copy)]
    struct Case {
        weight: &'static str,
        shape: [usize; 3],
        kib: [usize; 2],
    }

    fn sample(i: usize, seed: u32) -> f64 {
        let x = (i as u32 ^ seed).wrapping_mul(0x9e3779b9);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        f64::from((x >> 20) as i32 - 2048) / 997.
    }

    pub fn run<D: Device>(device: D, name: &str) -> Result<(), TensorError> {
        let mut device = Panels {
            device,
            resident: false,
            additions: 0,
        };
        println!(
            "backend,weight,m,k,n,budget,trial,mode,ns,h2d,d2h,gpu_steps,cpu_steps,stream_steps,device_adds,peak,max_abs"
        );
        for (weight, shape, kib) in [
            ("Float32", [65, 1027, 1], [64, 128]),
            ("Float32", [32, 4099, 511], [512, 2048]),
            ("Float32", [96, 8193, 1024], [2048, 8192]),
            ("Float64", [7, 521, 97], [128, 256]),
            ("Int8", [2, 1315, 67], [4, 6]),
            ("Int8", [24, 4099, 259], [12, 20]),
            ("Q8_0", [2, 1344, 67], [4, 6]),
            ("Q8_0", [12, 4128, 259], [12, 20]),
        ] {
            let case = Case { weight, shape, kib };
            let [m, k, n] = shape;
            let tag = if weight == "Float64" {
                "Float64"
            } else {
                "Float32"
            };
            let graph: tensor_engine_ir::Graph =
                format!("(graph (per_row x {tag}) (shared w {weight}) (output (matmul x w)))")
                    .parse()?;
            let x = (0..m * k).map(|i| sample(i, 1));
            let w = (0..k * n).map(|i| sample(i, 42));
            let lhs = |dtype| TensorDescriptor::new(dtype, vec![k]);
            let rhs = |dtype| TensorDescriptor::new(dtype, vec![k, n]);
            match weight {
                "Float64" => {
                    let g = graph.resolve(&[lhs(DType::Float64), rhs(DType::Float64)])?;
                    suite(
                        &mut device,
                        name,
                        case,
                        &g,
                        &x.collect::<Vec<_>>(),
                        BufferView::from_slice(&w.collect::<Vec<_>>()),
                    )?;
                }
                "Float32" => {
                    let g = graph.resolve(&[lhs(DType::Float32), rhs(DType::Float32)])?;
                    suite(
                        &mut device,
                        name,
                        case,
                        &g,
                        &x.map(|v| v as f32).collect::<Vec<_>>(),
                        BufferView::from_slice(&w.map(|v| v as f32).collect::<Vec<_>>()),
                    )?;
                }
                "Int8" => {
                    let g = graph.resolve(&[lhs(DType::Float32), rhs(DType::Int8)])?;
                    suite(
                        &mut device,
                        name,
                        case,
                        &g,
                        &x.map(|v| v as f32).collect::<Vec<_>>(),
                        BufferView::from_slice(&w.map(|v| (v * 56.) as i8).collect::<Vec<_>>()),
                    )?;
                }
                "Q8_0" => {
                    let g = graph.resolve(&[
                        lhs(DType::Float32),
                        TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, vec![k, n]),
                    ])?;
                    let bits = [0x2400u16, 0x2800, 0x2c00];
                    let blocks = (0..k * n / 32)
                        .map(|i| Q8Block {
                            scale: bits[i % bits.len()].to_le_bytes(),
                            values: std::array::from_fn(|j| (sample(i * 32 + j, 42) * 56.) as i8),
                        })
                        .collect::<Vec<_>>();
                    suite(
                        &mut device,
                        name,
                        case,
                        &g,
                        &x.map(|v| v as f32).collect::<Vec<_>>(),
                        BufferView::from_slice(&blocks),
                    )?;
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    }

    fn suite<D: Device, F: Element + Into<f64> + Default>(
        device: &mut Panels<D>,
        name: &str,
        case: Case,
        graph: &ResolvedGraph<'_>,
        x: &[F],
        w: BufferView<'_>,
    ) -> Result<(), TensorError> {
        let [m, k, n] = case.shape;
        let input = [BufferView::from_slice(x), w];
        let args = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
            descriptor: graph.descriptor(graph.graph().inputs()[i]).unwrap().clone(),
            rows: m,
            is_constant: i == 1,
            data: input[i],
        });
        let mut reference = vec![F::default(); m * n];
        let mut result = reference.clone();
        let execute = |device: &mut Panels<D>, out: &mut [F], budget| {
            device.additions = 0;
            let mut session = DeviceSession::new(device);
            session.set_k_tiling(true);
            session.set_profiling(true);
            session.set_k_pipeline(false);
            let mut outputs = [TensorBatchOutput {
                descriptor: graph.output_descriptors()[0].clone(),
                rows: m,
                data: MutableBufferView::from_slice(out),
            }];
            let start = Instant::now();
            session.execute(graph, &args, &[], &mut outputs, budget)?;
            Ok::<_, TensorError>((start.elapsed().as_nanos(), session.resources()))
        };
        let print = |budget, trial, mode, ns, r: DeviceResources, additions, error| {
            println!(
                "{name},{},{m},{k},{n},{budget},{trial},{mode},{ns},{},{},{},{},{},{additions},{},{error:e}",
                case.weight,
                r.uploaded_bytes,
                r.downloaded_bytes,
                r.gpu_steps,
                r.cpu_steps,
                r.stream_steps,
                r.peak_bytes
            );
        };
        execute(device, &mut reference, 0)?;
        for trial in 0..TRIALS {
            let (ns, r) = execute(device, &mut reference, 0)?;
            assert_eq!((r.gpu_steps, r.cpu_steps), (0, 1));
            print(0, trial, "cpu", ns, r, 0, 0.);
        }
        let max = reference.iter().fold(0f64, |r, &v| r.max(v.into().abs()));
        let tolerance = if case.weight == "Float64" {
            1e-11
        } else {
            5e-5
        };
        for kib in case.kib {
            let budget = kib << 10;
            for trial in 0..=TRIALS {
                let mut up = 0;
                for resident in [trial % 2 == 0, trial % 2 != 0] {
                    device.resident = resident;
                    let (ns, r) = execute(device, &mut result, budget)?;
                    let additions = device.additions;
                    let final_bytes = size_of_val(&result[..]);
                    assert_eq!((r.gpu_steps, r.cpu_steps, r.stream_steps), (1, 0, 1));
                    assert!(r.peak_bytes <= budget);
                    if up == 0 {
                        up = r.uploaded_bytes;
                    }
                    assert_eq!(up, r.uploaded_bytes);
                    if resident {
                        assert!(additions > 0 && r.downloaded_bytes == final_bytes);
                    } else {
                        assert!(additions == 0 && r.downloaded_bytes > final_bytes);
                    }
                    let error = result.iter().zip(&reference).fold(0f64, |error, (&x, &y)| {
                        let delta = (x.into() - y.into()).abs();
                        assert!(delta.is_finite());
                        error.max(delta)
                    });
                    assert!(
                        error <= tolerance * max.max(1.),
                        "{}, {:?}: {error:e}",
                        case.weight,
                        case.shape
                    );
                    if trial != 0 {
                        print(
                            budget,
                            trial,
                            if resident { "resident" } else { "host" },
                            ns,
                            r,
                            additions,
                            error,
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    bench::run(tensor_engine_metal::Device::new()?, "metal")
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    bench::run(tensor_engine_cuda::Device::new()?, "cuda")
}

#[cfg(not(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
)))]
fn main() {}
