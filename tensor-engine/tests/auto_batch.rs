#![cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
use tensor_engine_ir::{Cardinality, GraphBuilder, ShapeConstraint, TensorType};
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{Device, DeviceSession};

#[test]
#[ignore = "requires a GPU"]
fn compare() {
    for separate in [false, true] {
        for (batch, k, n) in [
            (4, 127, 65),
            (32, 256, 512),
            (32, 1024, 1024),
            (128, 1024, 1024),
        ] {
            run(separate, batch, k, n);
        }
    }
}

fn run(separate: bool, batch: usize, k: usize, n: usize) {
    let mut b = GraphBuilder::new();
    let ty = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
    let w = b.input(ty.clone(), Cardinality::Shared);
    let count = if separate { batch } else { 1 };
    let xs: Vec<_> = (0..count)
        .map(|_| b.input(ty.clone(), Cardinality::PerRow))
        .collect();
    let outputs: Vec<_> = (0..batch)
        .map(|i| {
            let x = if separate {
                xs[i]
            } else {
                b.slice(xs[0], 0, i, 1).unwrap()
            };
            b.matmul(x, w).unwrap()
        })
        .collect();
    let orig = b.finish(outputs).unwrap();
    let mut types = vec![TensorDescriptor::new(DType::Float32, [k, n])];
    types.extend((0..count).map(|_| TensorDescriptor::new(DType::Float32, [batch / count, k])));
    let before = orig.resolve(&types).unwrap();
    let opt = before.auto_batch().unwrap();
    let after = opt.resolve(&types).unwrap();
    assert_eq!(before.output_descriptors(), after.output_descriptors());
    let data: Vec<Vec<_>> = types
        .iter()
        .enumerate()
        .map(|(i, t)| {
            (0..t.byte_size(1).unwrap() / 4)
                .map(|j| ((j * 7919 + i * 977) % 1009) as f32 / 1009. - 0.5)
                .collect()
        })
        .collect();
    let args: Vec<_> = types
        .iter()
        .enumerate()
        .map(|(i, t)| TensorBatch {
            descriptor: t.clone(),
            rows: 1,
            is_constant: i == 0,
            data: BufferView::from_slice(&data[i]),
        })
        .collect();
    let mut reference = Vec::new();
    for (mode, g) in [("original", &before), ("batched", &after)] {
        let mut gpu = Gpu::new().unwrap();
        #[allow(clippy::arc_with_non_send_sync)]
        let buffers: Vec<_> = args
            .iter()
            .map(|a| Some(Arc::new(Device::upload(&mut gpu, a.data).unwrap())))
            .collect();
        let mut session = DeviceSession::new(&mut gpu);
        #[cfg(target_os = "linux")]
        session.set_fusion(tensor_engine_cuda::PackRows);
        let mut times = Vec::new();
        let mut peak = 0;
        let mut last = None;
        let reps = if std::env::var_os("TE_BATCH_TRACE").is_some() {
            1
        } else {
            24
        };
        for i in 0..reps {
            let t = Instant::now();
            let out = session
                .execute_batch_resident(g, &args, &buffers, &[], 1, 512 << 20)
                .unwrap();
            times.push(t.elapsed().as_nanos());
            let r = session.resources();
            assert_eq!((r.uploaded_bytes, r.downloaded_bytes), (0, 0));
            peak = peak.max(r.peak_bytes);
            if i + 1 == reps {
                last = Some(out)
            }
        }
        drop(session);
        #[cfg(target_os = "macos")]
        let counts = format!(
            "{},{}",
            gpu.dispatch_count() / reps,
            gpu.mps_product_count() / reps
        );
        #[cfg(target_os = "linux")]
        let counts = "NA,NA";
        let mut result = vec![0f32; batch * n];
        for (o, dst) in last.unwrap().iter().zip(result.chunks_mut(n)) {
            gpu.download_output(o, &mut MutableBufferView::from_slice(dst))
                .unwrap();
        }
        let mut err = 0f32;
        if mode == "original" {
            reference = result
        } else {
            for (&x, &y) in reference.iter().zip(&result) {
                err = err.max((x - y).abs());
                assert!((x - y).abs() < 0.0001, "{x} vs {y}");
            }
        }
        let samples = if reps == 1 {
            &mut times[..]
        } else {
            &mut times[3..]
        };
        samples.sort_unstable();
        println!(
            "batch,{separate},{batch},{k},{n},{mode},{},{counts},{peak},{err}",
            samples[samples.len() / 2]
        );
    }
}
