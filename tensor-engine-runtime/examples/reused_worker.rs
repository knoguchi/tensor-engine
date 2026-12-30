//! Calibrate the one-thread scope and warm CPU matrix panels.
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::{PackedMatrix, matmul, matmul_packed};
fn main() {
    if std::env::args().any(|s| s == "--setup") {
        return setup();
    }
    let pool = rayon_core::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    if std::env::args().any(|a| a == "--launch") {
        let mut times = Vec::new();
        for _ in 0..101 {
            let start = Instant::now();
            pool.in_place_scope(|s| {
                s.spawn(|_| {
                    std::hint::black_box(1);
                })
            });
            times.push(start.elapsed().as_nanos());
        }
        times.sort_unstable();
        println!("{}", times[50]);
        return;
    }
    println!("m,k,n,trial,ns");
    for (k, n) in [(1024, 1024), (2048, 1024)] {
        let w = vec![0.25f32; k * n];
        for rows in [8, 16, 32, 64, 128, 256, 512, 1024] {
            let x = vec![0.5f32; rows * k];
            let mut out = vec![0f32; rows * n];
            let mut packed = None;
            for trial in 0..19 {
                let start = Instant::now();
                pool.in_place_scope(|s| {
                    s.spawn(|_| {
                        let a = TensorBatch {
                            descriptor: TensorDescriptor::new(DType::Float32, [k]),
                            rows,
                            is_constant: false,
                            data: BufferView::from_slice(&x),
                        };
                        let b = TensorBatch {
                            descriptor: TensorDescriptor::new(DType::Float32, [k, n]),
                            rows,
                            is_constant: true,
                            data: BufferView::from_slice(&w),
                        };
                        let mut y = TensorBatchOutput {
                            descriptor: TensorDescriptor::new(DType::Float32, [n]),
                            rows,
                            data: MutableBufferView::from_slice(&mut out),
                        };
                        if rows >= PackedMatrix::MIN_ROWS && packed.is_none() {
                            packed = PackedMatrix::new(&b);
                        }
                        match &packed {
                            Some(p) => matmul_packed(&a, &b, p, &mut y),
                            None => matmul(&a, &b, &mut y),
                        }
                        .unwrap();
                    })
                });
                let ns = start.elapsed().as_nanos();
                assert!(out.iter().all(|&y| y == k as f32 / 8.));
                if trial >= 2 {
                    println!("{rows},{k},{n},{trial},{ns}");
                }
            }
        }
    }
}

// Measure synchronous pool construction separately from work on the CPU lane.
// Each sample starts with a fresh thread and freshly allocated panels.
fn setup() {
    let k: usize = std::env::args().nth(2).unwrap().parse().unwrap();
    let n = 1024;
    let values = vec![0.25f32; k * n];
    let weight = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [k, n]),
        rows: 1,
        is_constant: true,
        data: BufferView::from_slice(&values),
    };

    let start = Instant::now();
    let pool = rayon_core::ThreadPoolBuilder::new()
        .num_threads(1)
        .thread_name(|_| "tensor-matmul".into())
        .build()
        .unwrap();
    let start_ns = start.elapsed().as_nanos();
    let pack_ns = pool.install(|| {
        let start = Instant::now();
        let panels = PackedMatrix::new(&weight).expect("packing required for calibration");
        let elapsed = start.elapsed().as_nanos();
        std::hint::black_box(panels);
        elapsed
    });
    println!("{k},{n},{start_ns},{pack_ns}");
}
