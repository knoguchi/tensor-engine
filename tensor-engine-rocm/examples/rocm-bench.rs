//! A small, reproducible check for a new ROCm installation.
use std::{error::Error, process::Command, time::Instant};
use tensor_engine_core::{
    BufferView, DType, Encoding, MutableBufferView, Q8Block, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_rocm::Device;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn median_ms(mut run: impl FnMut() -> std::result::Result<(), TensorError>) -> Result<f64> {
    run()?;
    let mut samples = [0.; 11];
    for sample in &mut samples {
        let start = Instant::now();
        run()?;
        *sample = start.elapsed().as_secs_f64() * 1000.;
    }
    samples.sort_unstable_by(f64::total_cmp);
    Ok(samples[samples.len() / 2])
}

fn output(data: &mut [f32], rows: usize, n: usize) -> TensorBatchOutput<'_> {
    TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, [n]),
        data: MutableBufferView::from_slice(data),
        rows,
    }
}

fn benchmark(device: &Device, rows: usize, k: usize, n: usize, smoke: bool) -> Result<()> {
    // Every 32-value activation group has scale 1. Products and partial sums
    // fit exactly in f32, so all four paths must agree with the CPU exactly.
    let mut seed = 42u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 16
    };
    let x: Vec<_> = (0..rows * k)
        .map(|i| {
            if i % 32 == 0 {
                127.
            } else {
                (next() % 255) as f32 - 127.
            }
        })
        .collect();
    let codes: Vec<_> = (0..k * n).map(|_| (next() % 63) as i8 - 31).collect();
    let dense: Vec<_> = codes.iter().map(|&v| f32::from(v) / 32.).collect();
    let blocks: Vec<_> = codes
        .as_chunks::<32>()
        .0
        .iter()
        .map(|chunk| Q8Block {
            scale: 0x2800u16.to_le_bytes(), // binary16 1/32
            values: *chunk,
        })
        .collect();
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [k]),
        data: BufferView::from_slice(&x),
        rows,
        is_constant: false,
    };
    let q8 = TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [k, n]);
    for (name, descriptor, data) in [
        (
            "f32",
            TensorDescriptor::new(DType::Float32, [k, n]),
            BufferView::from_slice(&dense),
        ),
        (
            "int8",
            TensorDescriptor::new(DType::Int8, [k, n]),
            BufferView::from_slice(&codes),
        ),
        ("q8_0", q8.clone(), BufferView::from_slice(&blocks)),
        ("q8_1", q8, BufferView::from_slice(&blocks)),
    ] {
        let rhs = TensorBatch {
            descriptor,
            data,
            rows,
            is_constant: true,
        };
        let weights = if name == "q8_1" {
            device.upload_q81(&rhs)?
        } else {
            device.upload(&rhs)?
        };
        let mut expected = vec![0.; rows * n];
        let mut actual = vec![f32::NAN; rows * n];
        tensor_engine_cpu::matmul(&lhs, &rhs, &mut output(&mut expected, rows, n))?;
        device.matmul(&lhs, &weights, &mut output(&mut actual, rows, n))?;
        if let Some(i) = expected.iter().zip(&actual).position(|(a, b)| a != b) {
            return Err(format!(
                "{name} {rows}x{k}x{n} mismatch at {i}: CPU {} GPU {}",
                expected[i], actual[i]
            )
            .into());
        }
        if smoke {
            println!("{name} {rows}x{k}x{n} OK");
            continue;
        }
        let cpu_ms = median_ms(|| {
            tensor_engine_cpu::matmul(&lhs, &rhs, &mut output(&mut expected, rows, n))
        })?;
        let gpu_ms =
            median_ms(|| device.matmul(&lhs, &weights, &mut output(&mut actual, rows, n)))?;
        println!(
            "{name:5} {rows:4} {k:4} {n:4} {cpu_ms:10.4} {gpu_ms:10.4} {:8.2}x OK",
            cpu_ms / gpu_ms
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let smoke = std::env::args().nth(1).as_deref() == Some("--smoke");
    println!("Experimental ROCm benchmark, device 0");
    if let Ok(info) = Command::new("rocminfo").output() {
        for line in String::from_utf8_lossy(&info.stdout).lines().map(str::trim) {
            if line.starts_with("Marketing Name:")
                || (line.starts_with("Name:") && line.contains("gfx"))
            {
                println!("{line}");
            }
        }
    }
    let device = Device::new()?;
    println!("rocBLAS available: {}", device.has_rocblas());
    if smoke {
        return benchmark(&device, 17, 64, 33, true);
    }
    println!("Median of 11 calls, resident weights, includes input and output transfers");
    println!("path  rows    K    N     CPU ms     GPU ms  speedup");
    for rows in [1, 64, 512] {
        benchmark(&device, rows, 1024, 1024, false)?;
    }
    Ok(())
}
