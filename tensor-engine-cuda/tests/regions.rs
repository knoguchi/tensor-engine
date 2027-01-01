//! Dynamic inputs must be rebound even when the CUDA topology is unchanged.
#![cfg(target_os = "linux")]
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor,
};
use tensor_engine_cuda::Device;
use tensor_engine_runtime::{EvictionPolicy, RegionStats, ResidentPipeline};

fn input<T: tensor_engine_core::Element>(x: &[T], ty: DType) -> TensorBatch<'_> {
    TensorBatch {
        descriptor: TensorDescriptor::new(ty, [x.len()]),
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(x),
    }
}
fn pipeline() -> ResidentPipeline<Device> {
    ResidentPipeline::new(
        Device::new().unwrap().with_region_replay(),
        1 << 20,
        EvictionPolicy::Lru,
        8,
    )
}

#[test]
#[ignore = "requires CUDA"]
fn rebind_then_invalidate_on_shape_change() {
    let mut p = pipeline();
    let mut retained = vec![];
    for (i, n) in [32, 32, 32, 33, 33, 33].into_iter().enumerate() {
        let x = vec![i as f32 + 1.; n];
        let graph = "(graph (per_row x Float32) (output (mul (add x x) x)))"
            .parse()
            .unwrap();
        let y = p
            .submit(
                1,
                graph,
                &[input(&x, DType::Float32)],
                &[None],
                &[],
                1,
                12 * n,
            )
            .unwrap();
        retained.push((y.buffers[0].clone(), x));
    }
    for (y, x) in retained {
        let mut out = vec![0f32; x.len()];
        p.download_output(&y, &mut MutableBufferView::from_slice(&mut out))
            .unwrap();
        assert_eq!(out, vec![2. * x[0] * x[0]; x.len()]);
    }
    assert_eq!(
        p.region_stats(),
        RegionStats {
            captures: 2,
            replays: 2,
            invalidations: 1
        }
    );
}

#[test]
#[ignore = "requires CUDA"]
fn changed_indices_invalid_index_and_retry() {
    let mut p = pipeline().with_fusion();
    let x = [1f32, 2., 3., 4.];
    for i in [0, 1, 3, 4, 2] {
        let ids = [i as u32; 4];
        let graph = "(graph (per_row x Float32) (per_row ids UInt32)
            (output (add x (mul (gather x ids 0) 0.5)) (mul x x)))"
            .parse()
            .unwrap();
        let y = p
            .submit(
                1,
                graph,
                &[input(&x, DType::Float32), input(&ids, DType::UInt32)],
                &[None, None],
                &[],
                1,
                128,
            )
            .unwrap();
        if i == 4 {
            assert_eq!(p.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
            continue;
        }
        let mut out = [0f32; 4];
        p.download_output(&y.buffers[0], &mut MutableBufferView::from_slice(&mut out))
            .unwrap();
        assert_eq!(out, x.map(|v| v + x[i as usize] * 0.5));
    }
    assert!(p.region_stats().replays >= 2);
}

#[test]
#[ignore = "requires CUDA"]
fn varying_branch_does_not_invalidate_independent_region() {
    let mut p = pipeline();
    for n in [8usize, 9, 10, 11] {
        let x = [n as f32; 32];
        let y: Vec<_> = (0..n).map(|i| i as f32).collect();
        let graph = "(graph (per_row x Float32) (per_row y Float32)
                      (output (mul (add x x) x) (top_k_indices y 1)))"
            .parse()
            .unwrap();
        let result = p
            .submit(
                7,
                graph,
                &[input(&x, DType::Float32), input(&y, DType::Float32)],
                &[None, None],
                &[],
                1,
                1024,
            )
            .unwrap();
        let mut ix = [0u32];
        let mut out = [0f32; 32];
        p.download_output(
            &result.buffers[1],
            &mut MutableBufferView::from_slice(&mut ix),
        )
        .unwrap();
        p.download_output(
            &result.buffers[0],
            &mut MutableBufferView::from_slice(&mut out),
        )
        .unwrap();
        assert_eq!(ix, [n as u32 - 1]);
        assert_eq!(out, x.map(|v| 2. * v * v));
    }
    assert_eq!(
        p.region_stats(),
        RegionStats {
            captures: 1,
            replays: 2,
            invalidations: 0
        }
    );
}

#[test]
#[ignore = "requires CUDA"]
fn tight_budget_flushes_before_retaining_too_many_values() {
    let mut p = pipeline();
    let x = [2f32; 128];
    for budget in [8192, 8192, 8192, 1024, 1024, 8192] {
        p.set_budget(budget);
        let graph = "(graph (per_row x Float32) (output (sqrt (sqrt (sqrt (sqrt x))))))"
            .parse()
            .unwrap();
        let result = p
            .submit(
                9,
                graph,
                &[input(&x, DType::Float32)],
                &[None],
                &[],
                1,
                1024,
            )
            .unwrap();
        assert!(result.resources.peak_bytes <= budget);
        let mut out = [0f32; 128];
        p.download_output(
            &result.buffers[0],
            &mut MutableBufferView::from_slice(&mut out),
        )
        .unwrap();
        assert!(out.iter().all(|v| (*v - 2f32.powf(1. / 16.)).abs() < 1e-6));
    }
}

#[test]
#[ignore = "requires CUDA"]
fn replacing_a_graph_releases_its_executable() {
    let mut p = pipeline();
    let x = [2f32; 16];
    for (op, expected) in [("mul", 8.), ("add", 6.)] {
        for _ in 0..3 {
            let graph = format!("(graph (per_row x Float32) (output ({op} (add x x) x)))")
                .parse()
                .unwrap();
            let y = p
                .submit(3, graph, &[input(&x, DType::Float32)], &[None], &[], 1, 192)
                .unwrap();
            let mut out = [0f32; 16];
            p.download_output(&y.buffers[0], &mut MutableBufferView::from_slice(&mut out))
                .unwrap();
            assert_eq!(out, [expected; 16]);
        }
    }
    assert_eq!(
        p.region_stats(),
        RegionStats {
            captures: 2,
            replays: 2,
            invalidations: 1
        }
    );
}

#[test]
#[ignore = "requires CUDA"]
fn persistent_slots_rebind_only_retained_outputs_and_survive_trim() {
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{Device as Backend, DeviceSession};
    let mut gpu = Device::new().unwrap().with_region_replay();
    let graph: Graph = "(graph (per_row x Float32) (output (mul (add x x) x)))"
        .parse()
        .unwrap();
    let shape = TensorDescriptor::new(DType::Float32, [32]);
    let g = graph.resolve(&[shape]).unwrap();
    let mut session = DeviceSession::new(&mut gpu);
    let mut snapshot = None;
    for i in 1..=5 {
        let data = [i as f32; 32];
        let y = session
            .execute_batch_resident(&g, &[input(&data, DType::Float32)], &[None], &[], 1, 1024)
            .unwrap();
        let mut values = [0f32; 32];
        y[0].read(
            tensor_engine_core::MutableBufferView::from_slice(&mut values)
                .overwrite_bytes()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(values, [2. * (i * i) as f32; 32]);
        let stats = session.device().binding_stats();
        if i == 3 {
            assert_eq!((stats.reused, stats.updated), (2, 0));
            assert_eq!(
                session.device().resident_pool_stats().unwrap().allocations,
                3
            );
            snapshot = Some(y[0].clone());
        }
        if i == 4 {
            assert_eq!((stats.reused, stats.updated), (4, 1));
        }
    }
    let snapshot = snapshot.unwrap();
    drop(session);
    let mut values = [0f32; 32];
    gpu.set_resident_pool_limit(Some(0));
    assert_eq!(gpu.resident_pool_stats().unwrap().reserved_bytes, 128);
    gpu.download_output(&snapshot, &mut MutableBufferView::from_slice(&mut values))
        .unwrap();
    assert_eq!(values, [18.; 32]);
    drop(snapshot);
    assert_eq!(gpu.resident_pool_stats().unwrap().reserved_bytes, 0);
}

#[test]
#[ignore = "requires CUDA"]
fn interleaved_regions_reuse_equal_size_bindings() {
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::DeviceSession;
    let mut gpu = Device::new().unwrap().with_region_replay();
    let graphs: [Graph; 2] = [
        "(graph (per_row x Float32) (output (mul (add x x) x)))",
        "(graph (per_row x Float32) (output (add (mul (add x x) x) x)))",
    ]
    .map(|s| s.parse().unwrap());
    let mut session = DeviceSession::new(&mut gpu);
    for i in 0..10 {
        let x = (i + 1) as f32;
        let g = graphs[i % 2]
            .resolve(&[TensorDescriptor::new(DType::Float32, [32])])
            .unwrap();
        let data = [x; 32];
        let y = session
            .execute_batch_resident(&g, &[input(&data, DType::Float32)], &[None], &[], 1, 1024)
            .unwrap();
        let mut values = [0f32; 32];
        y[0].read(
            MutableBufferView::from_slice(&mut values)
                .overwrite_bytes()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(values, [2. * x * x + (i % 2) as f32 * x; 32]);
    }
    let stats = session.device().binding_stats();
    assert_eq!((stats.reused, stats.updated), (15, 0));
}
