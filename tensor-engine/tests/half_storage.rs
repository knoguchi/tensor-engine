//! End-to-end storage traffic, with no persistent weight cache.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
use std::time::Instant;
use tensor_engine_core::{
    BFloat16, BufferView, DType, Encoding, Float16, MutableBufferView, TensorBatch,
    TensorBatchOutput, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};
const BUDGET: usize = 256 << 20;

fn name(e: Encoding) -> &'static str {
    match e {
        Encoding::Plain => "Float32",
        Encoding::Float16 => "Float16",
        Encoding::BFloat16 => "BFloat16",
        _ => unreachable!(),
    }
}

#[test]
#[ignore = "requires hardware"]
fn all_storage_bits() {
    let mut gpu = Device::new().unwrap();
    let raw: Vec<u16> = (0..=u16::MAX).collect();
    for e in [Encoding::Float16, Encoding::BFloat16] {
        let g: Graph = format!("(graph (per_row x {}) (output (dequantize x)))", name(e))
            .parse()
            .unwrap();
        let d = TensorDescriptor::encoded(DType::Float32, e, [raw.len()]);
        let r = g.resolve(std::slice::from_ref(&d)).unwrap();
        let inputs = [TensorBatch {
            descriptor: d,
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(&raw),
        }];
        let mut s = DeviceSession::new(&mut gpu);
        s.set_profiling(true);
        for cpu in [true, false] {
            let mut y = vec![0f32; raw.len()];
            let mut outputs = [TensorBatchOutput {
                descriptor: r.output_descriptors()[0].clone(),
                rows: 1,
                data: MutableBufferView::from_slice(&mut y),
            }];
            if cpu {
                execute(&r, &inputs, &mut outputs).unwrap();
            } else {
                s.execute(&r, &inputs, &[], &mut outputs, BUDGET).unwrap();
                assert!(s.profile()[0].on_device);
            }
            for (&v, &bits) in y.iter().zip(&raw) {
                let expected = if e == Encoding::Float16 {
                    f32::from(Float16(bits))
                } else {
                    f32::from(BFloat16(bits))
                };
                assert_eq!(v.to_bits(), expected.to_bits(), "{e:?} {bits:x} cpu={cpu}");
            }
        }
    }
}

fn product(
    gpu: &mut Device,
    [m, k, n]: [usize; 3],
    enc: [Encoding; 2],
    measure: bool,
    periodic: bool,
) -> Vec<f32> {
    let [a, b] = enc.map(name);
    let graph: Graph = format!("(graph (per_row x {a}) (shared w {b}) (output (matmul x w)))")
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::encoded(DType::Float32, enc[0], [1, k]),
        TensorDescriptor::encoded(DType::Float32, enc[1], [k, n]),
    ];
    let resolved = graph.resolve(&types).unwrap();
    let mut seed = 0xdead_beefu32;
    let values = [m * k, k * n].map(|len| {
        (0..len)
            .map(|j| {
                if periodic {
                    return ((j * 7919 + 17) % 1009) as f32 / 1009. - 0.5;
                }
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed >> 8) as f32 / 16777216. - 0.5
            })
            .collect::<Vec<_>>()
    });
    let packed = [0, 1].map(|i| {
        values[i]
            .iter()
            .map(|&v| {
                if enc[i] == Encoding::Float16 {
                    Float16::from(v).0
                } else {
                    BFloat16::from(v).0
                }
            })
            .collect::<Vec<_>>()
    });
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: m,
        is_constant: i == 1,
        data: if enc[i] == Encoding::Plain {
            BufferView::from_slice(&values[i])
        } else {
            BufferView::from_slice(&packed[i])
        },
    });
    let mut cpu = vec![0f32; m * n];
    let mut y = cpu.clone();
    let out = TensorDescriptor::new(DType::Float32, [1, n]);
    execute(
        &resolved,
        &inputs,
        &mut [TensorBatchOutput {
            descriptor: out.clone(),
            rows: m,
            data: MutableBufferView::from_slice(&mut cpu),
        }],
    )
    .unwrap();
    let mut session = DeviceSession::new(gpu);
    let mut times = Vec::new();
    let mut kernel = "unreported";
    let mut outputs = [TensorBatchOutput {
        descriptor: out,
        rows: m,
        data: MutableBufferView::from_slice(&mut y),
    }];
    session.set_profiling(true);
    for i in 0..if measure { 25 } else { 1 } {
        let start = Instant::now();
        session
            .execute(&resolved, &inputs, &[], &mut outputs, BUDGET)
            .unwrap();
        if i >= 4 {
            times.push(start.elapsed().as_nanos());
        }
        if i == 0 {
            let steps = session.profile();
            assert_eq!(steps.len(), 1);
            kernel = steps[0].kernel.unwrap_or("unreported");
            assert!(
                steps[0].on_device && steps[0].shared_cpu_rows == 0,
                "{steps:?}"
            );
            session.set_profiling(false);
        }
    }
    let r = session.resources();
    assert_eq!(
        r.uploaded_bytes,
        inputs.iter().map(|x| x.data.byte_len()).sum::<usize>()
    );
    assert_eq!(r.downloaded_bytes, m * n * 4);
    let error = max_error(&y, &cpu);
    assert!(error < 0.0001, "{a} {b}: {error}");
    if measure {
        times.sort_unstable();
        print!(
            "storage,{periodic},{m},{k},{n},{a},{kernel},{},{},{},{},{error},",
            times[times.len() / 2],
            r.uploaded_bytes,
            r.downloaded_bytes,
            r.peak_bytes
        );
    }
    y
}

fn max_error(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f32::max)
}

#[test]
#[ignore = "requires hardware"]
fn compare_storage() {
    let gpu = &mut Device::new().unwrap();
    use Encoding::{BFloat16 as B, Float16 as F, Plain};
    for (i, dims) in [
        [1, 513, 257],
        [17, 127, 65],
        [64, 512, 256],
        [256, 512, 512],
        [256, 512, 512],
    ]
    .into_iter()
    .enumerate()
    {
        // The last case uses identical periodic input streams. Their dot
        // products can nearly cancel, amplifying relative storage error.
        let periodic = i == 4;
        let reference = product(gpu, dims, [Plain; 2], true, periodic);
        println!("0,0");
        for e in [F, B] {
            let y = product(gpu, dims, [e; 2], true, periodic);
            let norm = |xs: &[f32]| xs.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
            let diff: Vec<_> = y.iter().zip(&reference).map(|(a, b)| a - b).collect();
            let rel = norm(&diff) / norm(&reference);
            println!("{},{rel}", max_error(&y, &reference));
            if !periodic {
                assert!(rel < if e == F { 0.001 } else { 0.01 });
            } else {
                assert!(max_error(&y, &reference) < if e == F { 0.002 } else { 0.05 });
            }
        }
    }
    for enc in [
        [F, B],
        [B, F],
        [Plain, F],
        [Plain, B],
        [B, Plain],
        [F, Plain],
    ] {
        product(gpu, [19, 33, 35], enc, false, false);
    }
}

#[test]
#[ignore = "requires hardware"]
fn accumulation_and_nonfinite_products() {
    let mut gpu = Device::new().unwrap();
    for e in [Encoding::Float16, Encoding::BFloat16] {
        let t = name(e);
        let g: Graph = format!("(graph (per_row x {t}) (shared w {t}) (output (matmul x w)))")
            .parse()
            .unwrap();
        let types = [[1, 3], [3, 1]].map(|s| TensorDescriptor::encoded(DType::Float32, e, s));
        let graph = g.resolve(&types).unwrap();
        let pack = |x: f32| {
            if e == Encoding::Float16 {
                Float16::from(x).0
            } else {
                BFloat16::from(x).0
            }
        };
        // Adding one in the storage precision would lose it.
        let x = [
            4096.,
            1.,
            -4096.,
            f32::INFINITY,
            0.,
            1.,
            f32::NEG_INFINITY,
            0.,
            1.,
            f32::INFINITY,
            1.,
            f32::NEG_INFINITY,
            f32::NAN,
            1.,
            1.,
        ]
        .map(pack);
        let w = [1.; 3].map(pack);
        let inputs = [0, 1].map(|i| TensorBatch {
            descriptor: types[i].clone(),
            rows: 5,
            is_constant: i == 1,
            data: BufferView::from_slice(if i == 0 { &x[..] } else { &w[..] }),
        });
        let mut session = DeviceSession::new(&mut gpu);
        session.set_profiling(true);
        for cpu in [true, false] {
            let mut out = [0.; 5];
            let mut outputs = [TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [1, 1]),
                rows: 5,
                data: MutableBufferView::from_slice(&mut out),
            }];
            if cpu {
                execute(&graph, &inputs, &mut outputs).unwrap();
            } else {
                session
                    .execute(&graph, &inputs, &[], &mut outputs, BUDGET)
                    .unwrap();
                assert!(session.profile()[0].on_device);
            }
            assert_eq!(&out[..3], &[1., f32::INFINITY, f32::NEG_INFINITY]);
            assert!(out[3].is_nan() && out[4].is_nan());
        }
    }
}
