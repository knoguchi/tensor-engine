//! Resident arithmetic with exact, separately rounded CPU references.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
use std::time::Instant;
use tensor_engine_core::{
    BFloat16, BufferView, DType, Element, Encoding, Float16, MutableBufferView, TensorDescriptor,
    native_half::{Accumulation, HalfOp},
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device;
use tensor_engine_runtime::{Device as Backend, DeviceOp, Operand};

fn edge<T: Element + From<f32> + Into<f32>>(
    gpu: &mut Device,
    op: HalfOp,
    x: &[f32],
    y: &[f32],
) -> Vec<f32> {
    let a: Vec<_> = x.iter().copied().map(T::from).collect();
    let b: Vec<_> = y.iter().copied().map(T::from).collect();
    let reference = tensor_engine_cpu::native_half::compute(op, &a, &b).unwrap();
    let lhs = Backend::upload(gpu, BufferView::from_slice(&a)).unwrap();
    let rhs = Backend::upload(gpu, BufferView::from_slice(&b)).unwrap();
    let z = gpu.native_half(op, T::ENCODING, &lhs, &rhs).unwrap();
    gpu.finish().unwrap();
    let mut out = vec![T::from(f32::NAN); reference.len()];
    gpu.download_output(&z, &mut MutableBufferView::from_slice(&mut out))
        .unwrap();
    for (&a, &b) in out.iter().zip(&reference) {
        assert_eq!(
            a.into().to_bits(),
            b.into().to_bits(),
            "{op:?} {:?}",
            T::ENCODING
        );
    }
    out.into_iter().map(Into::into).collect()
}

fn edges<T: Element + From<f32> + Into<f32>>(gpu: &mut Device, ulp: f32, max: f32) {
    let half = ulp / 2.;
    let a = edge::<T>(gpu, HalfOp::Add, &[1., 1. + ulp, max], &[half, half, max]);
    assert_eq!(a, [1., 1. + 2. * ulp, f32::INFINITY]);
    assert_eq!(
        edge::<T>(gpu, HalfOp::Sub, &[-max], &[max]),
        [f32::NEG_INFINITY]
    );
    assert_eq!(edge::<T>(gpu, HalfOp::Mul, &[max], &[2.]), [f32::INFINITY]);
    let sums = [Accumulation::Native, Accumulation::Float32].map(|accumulation| {
        edge::<T>(
            gpu,
            HalfOp::MatMul {
                m: 1,
                k: 3,
                n: 1,
                accumulation,
            },
            &[1., half, -1.],
            &[1.; 3],
        )[0]
    });
    assert_eq!(sums, [0., half]);
    println!(
        "edge261,{:?},{},{},{},{},{}",
        T::ENCODING,
        a[0],
        a[1],
        a[2],
        sums[0],
        sums[1]
    );
}

struct Case {
    name: &'static str,
    shape: [usize; 3],
    a: Vec<f32>,
    b: Vec<f32>,
    expected: Vec<f32>,
}

impl Case {
    fn new(name: &'static str, shape: [usize; 3]) -> Self {
        let [m, k, n] = shape;
        let product = name == "matmul";
        // Both inputs are exactly representable. Even the sum of the largest
        // absolute products fits in 24 bits before the common power of two.
        let a: Vec<_> = (0..m * k)
            .map(|i| (((i * 43 + i / 13) % 247) as i32 - 123) as f32 / 128.)
            .collect();
        let b: Vec<_> = (0..if product { k * n } else { m * k })
            .map(|i| {
                (((i * 17 + i / 19) % 251) as i32 - 125) as f32 / if product { 128. } else { 2048. }
            })
            .collect();
        let expected = if product {
            let mut result = vec![0.; m * n];
            for (i, row) in result.chunks_exact_mut(n).enumerate() {
                for j in 0..k {
                    for (v, &x) in row.iter_mut().zip(&b[j * n..(j + 1) * n]) {
                        *v += a[i * k + j] * x;
                    }
                }
            }
            result
        } else {
            a.iter()
                .zip(&b)
                .map(|(&x, &y)| match name {
                    "add" => x + y,
                    "sub" => x - y,
                    "mul" => x * y,
                    _ => unreachable!(),
                })
                .collect()
        };
        Self {
            name,
            shape,
            a,
            b,
            expected,
        }
    }

    fn measure<T: Element + From<f32> + Into<f32>>(
        &self,
        gpu: &mut Device,
        accumulation: Accumulation,
        round: usize,
        trace: bool,
    ) {
        #[cfg(target_os = "macos")]
        let mut isolated;
        #[cfg(target_os = "macos")]
        let gpu = if trace {
            isolated = Device::new().unwrap();
            isolated.trace_graph_memory();
            &mut isolated
        } else {
            gpu
        };
        let [m, k, n] = self.shape;
        let op = match self.name {
            "add" => HalfOp::Add,
            "sub" => HalfOp::Sub,
            "mul" => HalfOp::Mul,
            _ => HalfOp::MatMul {
                m,
                k,
                n,
                accumulation,
            },
        };
        let plain = T::ENCODING == Encoding::Plain;
        // The plain Float32 GPU map uses Add with a pre-negated RHS for Sub.
        let sub = plain && self.name == "sub";
        let a: Vec<_> = self.a.iter().copied().map(T::from).collect();
        let b: Vec<_> = self
            .b
            .iter()
            .map(|&v| T::from(if sub { -v } else { v }))
            .collect();
        let reference: Vec<f32> = if plain {
            self.expected.clone()
        } else {
            tensor_engine_cpu::native_half::compute(op, &a, &b)
                .unwrap()
                .into_iter()
                .map(Into::into)
                .collect()
        };
        let name = if self.name == "sub" { "add" } else { self.name };
        let graph: Graph =
            format!("(graph (per_row a Float32) (shared b Float32) (output ({name} a b)))")
                .parse()
                .unwrap();
        let types = [[m, k], if name == "matmul" { [k, n] } else { [m, k] }]
            .map(|s| TensorDescriptor::new(DType::Float32, s));
        let resolved = graph.resolve(&types).unwrap();
        let id = graph.outputs()[0];
        let dense = DeviceOp {
            id,
            node: graph.node(id),
            rows: 1,
            operands: &[false, true].map(|is_constant| Operand {
                descriptor: &types[usize::from(is_constant)],
                offset: 0,
                is_constant,
                is_converted: false,
            }),
            output: resolved.descriptor(id).unwrap(),
        };
        let lhs = Backend::upload(gpu, BufferView::from_slice(&a)).unwrap();
        let rhs = Backend::upload(gpu, BufferView::from_slice(&b)).unwrap();
        gpu.finish().unwrap();
        let up = (a.len() + b.len()) * size_of::<T>();
        let down = reference.len() * size_of::<T>();
        let mut result = vec![T::from(f32::NAN); reference.len()];
        let mut times = Vec::new();
        let runs = if trace { 1 } else { 12 };
        let mut placement = "cuda";
        for i in 0..runs {
            #[cfg(target_os = "macos")]
            let before = (gpu.dispatch_count(), gpu.mps_product_count());
            let start = Instant::now();
            let out = if plain {
                gpu.enqueue(&dense, &[&lhs, &rhs]).unwrap()
            } else {
                gpu.native_half(op, T::ENCODING, &lhs, &rhs).unwrap()
            };
            gpu.finish().unwrap();
            let ns = start.elapsed().as_nanos();
            #[cfg(target_os = "linux")]
            {
                placement = match (T::ENCODING, name == "matmul", accumulation) {
                    (Encoding::Plain, true, _) => "cuBLAS_SGEMM",
                    (Encoding::Plain, false, _) => "elementwise_f32",
                    (Encoding::Float16, false, _) => "fp16_binary",
                    (Encoding::BFloat16, false, _) => "bf16_binary",
                    (Encoding::Float16, true, Accumulation::Native) => "fp16_matmul",
                    (Encoding::BFloat16, true, Accumulation::Native) => "bf16_matmul",
                    (Encoding::Float16, true, Accumulation::Float32) => "fp16_matmul_f32",
                    (Encoding::BFloat16, true, Accumulation::Float32) => "bf16_matmul_f32",
                    _ => unreachable!(),
                };
                if !plain || name == "matmul" {
                    assert_eq!(gpu.last_kernel(), Some(placement));
                }
            }
            #[cfg(target_os = "macos")]
            {
                assert!(gpu.dispatch_count() > before.0 || gpu.mps_product_count() > before.1);
                placement = if gpu.mps_product_count() > before.1 {
                    "mps"
                } else {
                    "metal"
                };
            }
            if i >= 3 || trace {
                times.push(ns);
            }
            if i + 1 == runs {
                gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut result))
                    .unwrap();
            }
        }
        let mut max = 0f32;
        let mut squares = 0f64;
        for (i, (&v, &ref_value)) in result.iter().zip(&reference).enumerate() {
            let actual: f32 = v.into();
            assert_eq!(actual, ref_value, "{op:?} {:?} at {i}", T::ENCODING);
            let err = (actual - self.expected[i]).abs();
            max = max.max(err);
            squares += f64::from(err).powi(2);
        }
        let rmse = (squares / result.len() as f64).sqrt();
        let enc = if plain {
            "Float32".into()
        } else {
            format!("{:?}", T::ENCODING)
        };
        let acc = if name == "matmul" {
            format!("{accumulation:?}")
        } else {
            "none".into()
        };
        #[cfg(target_os = "macos")]
        if trace {
            let (sent, received, peak) = gpu.graph_memory();
            assert_eq!((sent, received, peak), (up as u64, down as u64, up + down));
            println!("live261,{},{m},{k},{n},{enc},{acc},{peak}", self.name);
        }
        for (i, ns) in times.into_iter().enumerate() {
            println!(
                "half261,{},{m},{k},{n},{enc},{acc},{round},{i},{ns},{up},{down},{max},{rmse},{placement}",
                self.name
            );
        }
    }

    fn compare(&self, gpu: &mut Device, trace: bool) {
        use Accumulation::{Float32, Native};
        let modes = if self.name == "matmul" { 5 } else { 3 };
        for round in 0..if trace { 1 } else { 3 } {
            for index in 0..modes {
                match (index + round) % modes {
                    0 => self.measure::<f32>(gpu, Float32, round, trace),
                    1 => self.measure::<Float16>(gpu, Native, round, trace),
                    2 => self.measure::<BFloat16>(gpu, Native, round, trace),
                    3 => self.measure::<Float16>(gpu, Float32, round, trace),
                    _ => self.measure::<BFloat16>(gpu, Float32, round, trace),
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a physical GPU"]
fn measure_native_half() {
    let mut gpu = Device::new().unwrap();
    let trace = std::env::var_os("TE_HALF_TRACE").is_some();
    if !trace {
        edges::<Float16>(&mut gpu, 1. / 1024., 65504.);
        edges::<BFloat16>(&mut gpu, 1. / 128., f32::from(BFloat16(0x7f7f)));
    }
    for len in [255, 65537, 1048576] {
        for name in ["add", "sub", "mul"] {
            Case::new(name, [1, len, 1]).compare(&mut gpu, trace);
        }
    }
    for shape in [[17, 33, 19], [128, 128, 128], [256, 512, 128]] {
        Case::new("matmul", shape).compare(&mut gpu, trace);
    }
}
