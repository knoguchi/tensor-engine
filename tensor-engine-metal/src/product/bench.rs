//! Isolate resident projections from graph planning, model loads and transfers.
use super::{Device, Product, Queue};
use objc2_metal::MTLBuffer;
use std::time::Instant;

fn run(device: &Device, rows: u32, k: u32, reverse: bool, repeats: usize) {
    let mut product = Product::new(rows, k, 1, 0);
    if reverse {
        product.rows = 1;
        product.m = rows;
        product.transpose = [0, 1];
    }
    let len = rows as usize;
    let vector: Vec<f32> = (0..k).map(|i| (i % 17) as f32 / 8. - 1.).collect();
    let weights: Vec<f32> = (0..rows * k).map(|i| (i % 19) as f32 / 8. - 1.).collect();
    let x = device.buffer_with(&vector).unwrap();
    let w = device.buffer_with(&weights).unwrap();
    let y = device.buffer_with(&vec![f32::NAN; len]).unwrap();
    let buffers = if reverse { [&x, &w, &y] } else { [&w, &x, &y] };
    let mut queue = Queue::new(device.queue.clone());
    let mps = device.mps_product_count();
    let mut times = Vec::new();
    for t in 0..repeats {
        let start = Instant::now();
        for _ in 0..32 {
            device.product(&mut queue, &product, buffers).unwrap();
            queue.submit();
        }
        queue.wait().unwrap();
        if t >= 5 {
            times.push(start.elapsed().as_nanos() / 32);
        }
    }
    // SAFETY: y holds len initialized Float32 values and the queue is drained.
    let data = unsafe { std::slice::from_raw_parts(y.contents().as_ptr().cast::<f32>(), len) };
    for (i, row) in weights.chunks_exact(k as usize).enumerate() {
        let expected: f32 = row.iter().zip(&vector).map(|(a, b)| a * b).sum();
        assert_eq!(data[i], expected);
    }
    if !times.is_empty() {
        times.sort_unstable();
        println!(
            "gemv,{rows},{k},{reverse},{},{}",
            times[times.len() / 2],
            device.mps_product_count() - mps
        );
    }
}

#[test]
#[ignore = "M4 Pro resident GEMV benchmark"]
fn resident_gemv() {
    let device = Device::new().unwrap();
    for (rows, k) in [
        (37, 65),
        (128, 128),
        (1024, 1024),
        (1024, 4096),
        (4096, 1024),
        (1025, 1023),
    ] {
        for reverse in [false, true] {
            run(&device, rows, k, reverse, 36);
        }
    }
}

#[test]
fn transposed_gemv_broadcasts_weights_and_vectors() {
    // An unaligned start, broadcasts on opposite axes and a partial SIMD
    // group in the dot product. Exact binary fractions isolate indexing.
    let d = Device::new().unwrap();
    let mut queue = Queue::new(d.queue.clone());
    for k in [32usize, 127, 128, 129, 255, 257] {
        let rows = 67;
        let x: Vec<_> = (0..1 + 2 * k).map(|i| (i % 11) as f32 / 8. - 0.5).collect();
        let w: Vec<_> = (0..3 + 3 * rows * k)
            .map(|i| (i % 13) as f32 / 8. - 0.5)
            .collect();
        let xb = d.buffer_with(&x).unwrap();
        let wb = d.buffer_with(&w).unwrap();
        let y = d.buffer_with(&vec![f32::NAN; 6 * rows]).unwrap();
        let mut p = Product::new(1, k as u32, rows as u32, 0);
        p.transpose = [1, 1];
        p.batch.axes = 2;
        p.batch.count = 6;
        p.batch.dims[..2].copy_from_slice(&[2, 3]);
        p.batch.a_start = 1;
        p.batch.b_start = 3;
        p.batch.a[0] = k as u32;
        p.batch.b[1] = (rows * k) as u32;
        let count = d.dispatch_count();
        d.product(&mut queue, &p, [&xb, &wb, &y]).unwrap();
        queue.submit();
        queue.wait().unwrap();
        assert_eq!(d.dispatch_count(), count + 1);
        // SAFETY: y was initialized with six vectors. GPU writes have finished.
        let output =
            unsafe { std::slice::from_raw_parts(y.contents().as_ptr().cast::<f32>(), 6 * rows) };
        for (i, xi) in x[1..].chunks_exact(k).enumerate() {
            for (j, row) in w[3..].chunks_exact(k).enumerate() {
                let expected: f32 = row.iter().zip(xi).map(|(a, b)| a * b).sum();
                assert_eq!(output[i * 3 * rows + j], expected);
            }
        }
    }
}
