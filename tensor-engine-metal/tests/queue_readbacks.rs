//! Queueing independent readbacks should not rescan every other live request.
#![cfg(target_os = "macos")]

use std::{sync::Arc, time::Instant};
use tensor_engine_core::BufferView;
use tensor_engine_metal::Device;
use tensor_engine_runtime::Device as _;

#[allow(
    clippy::arc_with_non_send_sync,
    reason = "read_async retains an Arc of the source"
)]
fn copies(count: usize, repeats: usize) {
    let mut gpu = Device::new().unwrap();
    gpu.trace_graph_memory();
    let input = [13u8; 64];
    let src = Arc::new(
        tensor_engine_runtime::Device::upload(&mut gpu, BufferView::from_slice(&input)).unwrap(),
    );
    let mut samples = Vec::new();
    for n in 1..=repeats {
        let mut outputs = vec![[0; 64]; count];
        let mut fences = Vec::with_capacity(count);
        let start = Instant::now();
        for (i, dst) in outputs.iter_mut().enumerate() {
            // SAFETY: src is unchanged after upload. Destinations remain
            // allocated and untouched until all fences are dropped.
            let fence = unsafe { src.read_async(dst) }.unwrap();
            if i % 3 == 0 {
                fence.wait();
            } else {
                fences.push(fence);
            }
        }
        samples.push(start.elapsed().as_nanos());
        // Force a non-idle queue to drain the deferred requests.
        let slice = gpu.resident_slice(&src, 1..9).unwrap().unwrap();
        gpu.finish().unwrap();
        let expected = (n * count * input.len()) as u64;
        assert_eq!(gpu.graph_memory().1, expected);
        drop(fences);
        drop(slice);
        assert_eq!(gpu.graph_memory().1, expected);
        assert!(outputs.iter().all(|x| *x == input));
    }
    samples.sort_unstable();
    println!("copies={count} median_enqueue_ns={}", samples[repeats / 2]);
}

#[test]
fn early_and_deferred_fences_copy_exactly_once() {
    copies(37, 3)
}

#[test]
#[ignore = "Metal readback queue microbenchmark"]
fn submission_latency() {
    for n in [8, 128, 1024] {
        copies(n, 31)
    }
}
