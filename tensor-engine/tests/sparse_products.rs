//! Resident dense and sparse products with the same row-major Float32 RHS.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]

use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorDescriptor,
    sparse::{Coo, Csr, Duplicates},
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device;
use tensor_engine_runtime::{Device as Backend, DeviceOp, Operand};

fn prepare<T>(mut create: impl FnMut() -> T) -> (T, u128) {
    let mut times = Vec::new();
    for _ in 0..3 {
        let start = Instant::now();
        let obj = create();
        times.push(start.elapsed().as_nanos());
        std::hint::black_box(obj);
    }
    times.sort_unstable();
    (create(), times[1])
}

fn compare(gpu: &mut Device, m: usize, k: usize, n: usize, permille: usize, trace: bool) {
    // Multiplication by an odd number coprime to all tested element counts
    // permutes the linear coordinates. Keep exactly the first nnz ranks.
    let nnz = (m * k * permille + 500) / 1000;
    let mut a = vec![0f32; m * k];
    let mut offsets = vec![0u32];
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut values = Vec::new();
    for row in 0..m {
        for col in 0..k {
            let i = row * k + col;
            if (i * 0x9e37_79b1) % (m * k) < nnz {
                // Dyadic nonzeros give exact products and sums in any order.
                let x =
                    (1 + (i / 13) % 8) as f32 * if i.is_multiple_of(2) { 0.125 } else { -0.125 };
                rows.push(row as u32);
                cols.push(col as u32);
                values.push(x);
                a[i] = x;
            }
        }
        offsets.push(values.len() as u32);
    }
    assert_eq!(values.len(), nnz);
    let empty = offsets.windows(2).filter(|w| w[0] == w[1]).count();
    let (csr, csr_ns) =
        prepare(|| Csr::new(m, k, &offsets, &cols, &values, Duplicates::Sum).unwrap());
    rows.reverse();
    cols.reverse();
    values.reverse();
    let (coo, coo_ns) = prepare(|| Coo::new(m, k, &rows, &cols, &values).unwrap());
    let (converted, conversion_ns) = prepare(|| coo.to_csr(Duplicates::Sum).unwrap());
    assert_eq!(csr, converted);
    let csr_bytes = csr.storage_bytes();
    let coo_bytes = coo.storage_bytes();
    let dense_bytes = a.len() * 4;
    let b: Vec<f32> = (0..k * n)
        .map(|i| (((i * 13 + i / 7) % 17) as i32 - 8) as f32 * 0.125)
        .collect();
    let expected = tensor_engine_cpu::sparse::matmul(&csr, &b, n).unwrap();
    let graph: Graph = "(graph (per_row a Float32) (shared b Float32) (output (matmul a b)))"
        .parse()
        .unwrap();
    let types = [[m, k], [k, n]].map(|shape| TensorDescriptor::new(DType::Float32, shape));
    let resolved = graph.resolve(&types).unwrap();
    let id = graph.outputs()[0];
    let op = DeviceOp {
        id,
        node: graph.node(id),
        operands: &[false, true].map(|is_constant| Operand {
            descriptor: &types[usize::from(is_constant)],
            offset: 0,
            is_constant,
            is_converted: false,
        }),
        output: resolved.descriptor(id).unwrap(),
        rows: 1,
    };
    let rhs = Backend::upload(gpu, BufferView::from_slice(&b)).unwrap();
    gpu.finish().unwrap();
    let label = format!("{m},{k},{n},{permille}");
    println!(
        "prep260,{label},{nnz},{empty},{dense_bytes},{csr_bytes},{coo_bytes},{csr_ns},{coo_ns},{conversion_ns}"
    );
    // Keep only one representation of A resident at a time. When tracing,
    // collect one isolated operation per format, delimited by its readback.
    for round in 0..if trace { 1 } else { 4 } {
        let weights = if round < 2 { &csr } else { &converted };
        for sparse in [round % 2 == 1, round % 2 == 0] {
            let start = Instant::now();
            let dense =
                (!sparse).then(|| Backend::upload(gpu, BufferView::from_slice(&a)).unwrap());
            let packed = sparse.then(|| gpu.upload_csr(weights).unwrap());
            gpu.finish().unwrap();
            let upload_ns = start.elapsed().as_nanos();
            let (method, bytes) = if let Some(lhs) = &packed {
                assert_eq!(lhs.storage_bytes(), csr_bytes);
                ("csr", lhs.storage_bytes())
            } else {
                ("dense", dense_bytes)
            };
            let peak = bytes + (k + m) * n * 4;
            let runs = if trace { 1 } else { 12 };
            let mut samples = Vec::new();
            for iteration in 0..runs {
                let start = Instant::now();
                let output = match (&dense, &packed) {
                    (Some(lhs), None) => gpu.enqueue(&op, &[lhs, &rhs]).unwrap(),
                    (None, Some(lhs)) => gpu.sparse_matmul(lhs, &rhs, n).unwrap(),
                    _ => unreachable!(),
                };
                gpu.finish().unwrap();
                let ns = start.elapsed().as_nanos();
                #[cfg(target_os = "linux")]
                if !sparse {
                    assert_eq!(gpu.last_kernel(), Some("cuBLAS_SGEMM"));
                }
                if iteration >= 3 || trace {
                    samples.push(ns);
                }
                if iteration + 1 == runs {
                    let mut actual = vec![f32::NAN; m * n];
                    gpu.download_output(&output, &mut MutableBufferView::from_slice(&mut actual))
                        .unwrap();
                    for (i, (u, v)) in actual.iter().zip(&expected).enumerate() {
                        assert_eq!(u, v, "{label} {method} output {i}");
                    }
                }
            }
            for (trial, ns) in samples.into_iter().enumerate() {
                println!("sparse260,{label},{method},{round},{trial},{ns},{upload_ns},{peak},0");
            }
        }
    }
}

#[test]
#[ignore = "requires a physical GPU"]
fn measure_sparse_products() {
    let mut gpu = Device::new().unwrap();
    let trace = std::env::var_os("TE_SPARSE_TRACE").is_some();
    for (m, k, n) in [
        (127, 257, 17),
        (512, 512, 64),
        (1024, 1024, 128),
        (2048, 256, 32),
    ] {
        for permille in [1, 10, 100, 500, 1000] {
            compare(&mut gpu, m, k, n, permille, trace);
        }
    }
}
