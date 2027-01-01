//! Alternate working sets without rebuilding the execution plans.
#![cfg(target_os = "macos")]
use std::time::Instant;
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor};
use tensor_engine_metal::Device;
use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};

fn input(data: &[f32]) -> TensorBatch<'_> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [data.len()]),
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(data),
    }
}

fn cycle(p: &mut ResidentPipeline<Device>, sizes: &[usize], iteration: usize) -> u128 {
    let mut elapsed = 0;
    for &n in sizes {
        let x = vec![(iteration + n) as f32; n];
        let graph = "(graph (per_row x Float32) (output (add x x)))"
            .parse()
            .unwrap();
        let start = Instant::now();
        let y = p
            .submit(n as u64, graph, &[input(&x)], &[None], &[], 1, 8 * n)
            .unwrap();
        p.finish().unwrap();
        elapsed += start.elapsed().as_nanos();
        let mut host = vec![0f32; n];
        p.download_output(&y.buffers[0], &mut MutableBufferView::from_slice(&mut host))
            .unwrap();
        assert!(host.iter().all(|v| *v == 2. * x[0]));
    }
    elapsed
}

#[test]
fn repeated_shapes_survive_intervening_finishes_and_budget_cuts() {
    let mut p =
        ResidentPipeline::with_shared_budget(Device::new().unwrap(), 65536, EvictionPolicy::Lru, 4);
    let sizes = [128, 512, 2048];
    cycle(&mut p, &sizes, 0);
    let cold = p.pool_stats().unwrap();
    assert!(cold.allocations > 0);
    for i in 1..5 {
        cycle(&mut p, &sizes, i);
    }
    let hot = p.pool_stats().unwrap();
    assert_eq!(cold.allocations, hot.allocations);
    assert!(hot.reuses > cold.reuses);
    assert_eq!(hot.reserved_bytes, hot.free_bytes);
    assert_eq!(p.memory().unwrap().live_bytes, 0);
    p.set_budget(0);
    assert_eq!(p.pool_stats().unwrap().reserved_bytes, 0);
    p.set_budget(16384);
    cycle(&mut p, &sizes, 5);
    assert!(p.pool_stats().unwrap().reserved_bytes <= 16384);
}

#[test]
fn retained_view_survives_trim_and_reuse() {
    let mut p =
        ResidentPipeline::with_shared_budget(Device::new().unwrap(), 4096, EvictionPolicy::Lru, 4);
    let graph = "(graph (per_row x Float32) (let* ((y (add x x))) (output (slice y 0 1 4))))"
        .parse()
        .unwrap();
    let retained = p
        .submit(1, graph, &[input(&[7.; 128])], &[None], &[], 1, 1024)
        .unwrap();
    p.finish().unwrap();
    cycle(&mut p, &[128, 256], 1);
    p.set_budget(0);
    assert_eq!(p.memory().unwrap().live_bytes, 512);
    let stats = p.pool_stats().unwrap();
    assert_eq!((stats.free_bytes, stats.reserved_bytes), (0, 512));
    let mut host = [0f32; 4];
    p.download_output(
        &retained.buffers[0],
        &mut MutableBufferView::from_slice(&mut host),
    )
    .unwrap();
    assert_eq!(host, [14.; 4]);
    drop(retained);
    assert_eq!(p.pool_stats().unwrap().reserved_bytes, 0);
}

#[test]
#[ignore = "alternating Metal buffer sizes"]
fn physical_reuse() {
    let sizes = [4096, 24576, 221184];
    println!("pair,policy,median_ns,allocations,reuses,reserved_bytes,peak_bytes,plan_hits");
    for pair in 0..6 {
        for policy in [pair % 2, 1 - pair % 2] {
            let budget = if policy == 0 { usize::MAX } else { 4 << 20 };
            let mut p =
                ResidentPipeline::new(Device::new().unwrap(), budget, EvictionPolicy::Lru, 4);
            for i in 0..3 {
                cycle(&mut p, &sizes, i);
            }
            let before = p.pool_stats().unwrap();
            let hits = p.plan_hits();
            let mut times: Vec<_> = (3..34).map(|i| cycle(&mut p, &sizes, i)).collect();
            times.sort_unstable();
            let after = p.pool_stats().unwrap();
            println!(
                "{pair},{policy},{},{},{},{},{},{}",
                times[15],
                after.allocations - before.allocations,
                after.reuses - before.reuses,
                after.reserved_bytes,
                after.peak_reserved_bytes,
                p.plan_hits() - hits
            );
        }
    }
}

#[test]
fn cancelled_outputs_become_reusable_only_after_completion() {
    use tensor_engine_runtime::ModelRequest;
    let mut p =
        ResidentPipeline::with_shared_budget(Device::new().unwrap(), 4096, EvictionPolicy::Lru, 4);
    let request = ModelRequest::default();
    let graph = "(graph (per_row x Float32) (output (add x x)))"
        .parse()
        .unwrap();
    let result = p.run_cancellable(&request, |chain| {
        let out = chain.submit(128, graph, &[input(&[9.; 128])], &[None], &[], 1, 1024)?;
        assert!(request.cancel());
        Ok(out)
    });
    assert_eq!(
        result.err().unwrap().code(),
        tensor_engine_core::ErrorCode::Cancelled
    );
    let m = p.memory().unwrap();
    assert_eq!((m.pending_bytes, m.live_bytes), (0, 0));
    let stats = p.pool_stats().unwrap();
    assert_eq!(stats.reserved_bytes, stats.free_bytes);
    cycle(&mut p, &[128], 7);
    assert_eq!(p.pool_stats().unwrap().allocations, stats.allocations);
}
