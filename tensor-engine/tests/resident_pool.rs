//! Alternate working sets without rebuilding the execution plans.
#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "rocm")))]
use std::time::Instant;
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor};
#[cfg(feature = "cuda")]
use tensor_engine_cuda::Device;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use tensor_engine_rocm::Device;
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
        let x: Vec<_> = (0..n).map(|j| (iteration + n + j) as f32).collect();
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
        assert!(host.iter().zip(&x).all(|(&y, &x)| y == 2. * x));
    }
    elapsed
}

#[test]
#[ignore = "requires CUDA or HIP"]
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
#[ignore = "requires CUDA or HIP"]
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

/// A sample sums three submit + finish intervals, including input upload.
/// Graph parsing, downloads and verification are outside these intervals.
/// Report warm counter deltas and the full lifetime high-water mark.
#[test]
#[ignore = "resident buffer microbenchmark on CUDA or HIP"]
fn measure() {
    const SMALL: usize = 4096;
    const LARGE: usize = 221184;
    const WARM: usize = 3;
    const TRIALS: usize = 31;
    let policies = [
        ("disabled", usize::MAX),
        ("pooled", 4 << 20),
        ("tight", 2 * LARGE * size_of::<f32>()),
    ];
    println!(
        "case,pattern,round,policy,budget_bytes,median_cycle_ns,allocations,reuses,reserved_bytes,peak_reserved_bytes,plan_hits"
    );
    for (pattern, sizes) in [
        ("fixed_small", [SMALL; 3]),
        ("fixed_large", [LARGE; 3]),
        ("alternating", [SMALL, 24576, LARGE]),
    ] {
        // Rotate the first policy to avoid always paying cold costs there.
        for round in 0..policies.len() {
            for i in 0..policies.len() {
                let (policy, budget) = policies[(round + i) % policies.len()];
                let mut p =
                    ResidentPipeline::new(Device::new().unwrap(), budget, EvictionPolicy::Lru, 4);
                for j in 0..WARM {
                    cycle(&mut p, &sizes, j);
                }
                let before = p.pool_stats().unwrap();
                let hits = p.plan_hits();
                let mut times: Vec<_> = (WARM..WARM + TRIALS)
                    .map(|j| cycle(&mut p, &sizes, j))
                    .collect();
                times.sort_unstable();
                let after = p.pool_stats().unwrap();
                let hits = p.plan_hits() - hits;
                assert_eq!(hits, (TRIALS * sizes.len()) as u64);
                let allocations = after.allocations - before.allocations;
                let reuses = after.reuses - before.reuses;
                assert!(after.peak_reserved_bytes > 0 && after.peak_reserved_bytes <= budget);
                assert_eq!(after.reserved_bytes, after.free_bytes);
                if budget == usize::MAX {
                    assert!(allocations > 0);
                    assert_eq!((reuses, after.reserved_bytes), (0, 0));
                } else if budget == 4 << 20 {
                    assert!(reuses > 0);
                    assert_eq!(allocations, 0);
                }
                println!(
                    "pool,{pattern},{round},{policy},{budget},{},{allocations},{reuses},{},{},{hits}",
                    times[TRIALS / 2],
                    after.reserved_bytes,
                    after.peak_reserved_bytes
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA or HIP"]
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

#[test]
#[ignore = "requires CUDA or HIP"]
fn rounded_capacity_and_abandoned_readback() {
    use tensor_engine_runtime::Device as Backend;
    let mut d = Device::new().unwrap();
    d.set_resident_pool_limit(Some(8));
    let mut value = Backend::upload(&mut d, BufferView::from_slice(&[3u8; 7])).unwrap();
    assert_eq!(d.resident_pool_stats().unwrap().reserved_bytes, 8);
    assert!(d.prefetch(&mut value, 8).unwrap());
    drop(value);
    let next = Backend::upload(&mut d, BufferView::from_slice(&[9u8; 7])).unwrap();
    let mut out = [0u8; 7];
    Backend::download(&mut d, &next, &mut out).unwrap();
    assert_eq!(out, [9; 7]);
    let stats = d.resident_pool_stats().unwrap();
    assert_eq!((stats.allocations, stats.reuses), (1, 1));
    d.set_resident_pool_limit(Some(7));
    drop(next);
    assert_eq!(d.resident_pool_stats().unwrap().reserved_bytes, 0);
}

#[test]
#[ignore = "requires CUDA or HIP"]
fn queued_outputs_outlive_pipeline() {
    let mut p =
        ResidentPipeline::with_shared_budget(Device::new().unwrap(), 16384, EvictionPolicy::Lru, 4);
    let mut kept = Vec::new();
    for i in 1..=8 {
        let graph = "(graph (per_row x Float32) (output (add x x)))"
            .parse()
            .unwrap();
        let y = p
            .submit(1, graph, &[input(&[i as f32; 128])], &[None], &[], 1, 1024)
            .unwrap();
        kept.push(y);
    }
    drop(p);
    for (i, result) in kept.iter().enumerate() {
        let mut bytes = [0; 512];
        result.buffers[0].read(&mut bytes).unwrap();
        assert!(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&v| f32::from_ne_bytes(v) == 2.0 * (i + 1) as f32)
        );
    }
}
