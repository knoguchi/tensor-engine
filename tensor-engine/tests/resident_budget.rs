//! Resident allocation lifetimes and cache admission on real devices.
#![cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{Device, EvictionPolicy, ResidentPipeline, SliceUpdate};
type Pipe = ResidentPipeline<Gpu>;
type Buffer = <Gpu as Device>::Buffer;
fn arg(n: usize) -> TensorBatch<'static> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [n]),
        data: BufferView::from_slice(&[] as &[f32]),
        is_constant: false,
        rows: 1,
    }
}
#[allow(
    clippy::arc_with_non_send_sync,
    reason = "ResidentPipeline takes Arc handles on a single Metal queue"
)]
fn gpu_with(data: &[f32]) -> (Gpu, Arc<Buffer>) {
    let mut g = Gpu::new().unwrap();
    let x = Arc::new(Device::upload(&mut g, BufferView::from_slice(data)).unwrap());
    (g, x)
}
fn views(pipe: &mut Pipe, x: Arc<Buffer>, n: usize) -> Vec<Arc<Buffer>> {
    let len = n / 2;
    let start = n / 4;
    pipe.submit(
        0,
        format!(
            "(graph (per_row x Float32) (output (slice x 0 0 {len}) (slice x 0 {start} {len})))"
        )
        .parse()
        .unwrap(),
        &[arg(n)],
        &[Some(x)],
        &[],
        1,
        n * 4,
    )
    .unwrap()
    .buffers
}
#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
fn overlapping_views_survive_the_last_queued_reader() {
    let (g, x) = gpu_with(&[1., 2., 3., 4., 5., 6., 7., 8.]);
    let mut pipe = Pipe::with_shared_budget(g, 48, EvictionPolicy::Lru, 2);
    let mut v = views(&mut pipe, x, 8);
    let m = pipe.memory().unwrap();
    assert_eq!((m.allocations, m.live_bytes), (1, 32));
    let add = "(graph (per_row a Float32) (per_row b Float32) (output (add a b)))";
    let result = pipe
        .submit(
            1,
            add.parse().unwrap(),
            &[arg(4), arg(4)],
            &[v.pop(), v.pop()],
            &[],
            1,
            48,
        )
        .unwrap();
    let m = pipe.memory().unwrap();
    assert_eq!((m.live_bytes, m.pending_bytes, m.peak_bytes), (16, 32, 48));
    let mut dst = [0f32; 4];
    pipe.download_output(
        &result.buffers[0],
        &mut MutableBufferView::from_slice(&mut dst),
    )
    .unwrap();
    assert_eq!(dst, [4., 6., 8., 10.]);
    assert_eq!(pipe.memory().unwrap().pending_bytes, 0);
    drop(result);
    assert_eq!(pipe.memory().unwrap().allocations, 0);
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
fn cached_views_and_copy_on_write_share_a_budget() {
    let (g, mut x) = gpu_with(&[1., 2., 3., 4., 5., 6., 7., 8.]);
    let mut p = Pipe::with_shared_budget(g, 48, EvictionPolicy::Lru, 2);
    let mut v = views(&mut p, x.clone(), 8);
    let graph = "(graph (per_row a Float32) (shared w Float32) (output (add a w)))";
    let mut w = arg(4);
    w.is_constant = true;
    for id in 1..=2 {
        let result = p
            .submit(
                id,
                graph.parse().unwrap(),
                &[arg(4), w.clone()],
                &[Some(v[0].clone()), Some(v[1].clone())],
                &[None, Some([1; 16])],
                1,
                48,
            )
            .unwrap();
        assert_eq!(result.resources.peak_bytes, 48);
        drop(result);
        p.finish().unwrap();
        assert_eq!(p.cached_bytes(), 32);
        assert_eq!(p.memory().unwrap().live_bytes, 32);
    }
    let u = SliceUpdate::new(&arg(8).descriptor, &arg(4).descriptor, 1, 0, 2).unwrap();
    p.set_budget(63);
    assert_eq!(
        p.update_slice(&mut x, &v[0], u).unwrap_err().code(),
        ErrorCode::ResourceExhausted
    );
    p.set_budget(64);
    p.update_slice(&mut x, &v[0], u).unwrap();
    p.finish().unwrap();
    assert_eq!(p.memory().unwrap().live_bytes, 64);
    let mut dst = [0f32; 4];
    p.download_output(&v[1], &mut MutableBufferView::from_slice(&mut dst))
        .unwrap();
    assert_eq!(dst, [3., 4., 5., 6.]);
    drop(x);
    v.clear();
    p.set_budget(0);
    assert_eq!(p.memory().unwrap().allocations, 0);
}
#[test]
#[ignore = "resident budget hardware benchmark"]
fn measure_budget() {
    const M: usize = 1 << 20;
    const N: usize = M;
    let data: Vec<_> = (0..N).map(|i| (i % 251) as f32).collect();
    let weights: Vec<_> = (1..=3).map(|id| vec![id as f32; N / 2]).collect();
    let graph = "(graph (per_row a Float32) (shared w Float32) (output (add a w)))";
    for queued in [false, true] {
        for mib in [10, 11, 12, 13, 14, 16] {
            let mut modes = [false, true];
            if std::env::var_os("TE_UNIFIED_FIRST").is_some() {
                modes.reverse();
            }
            for unified in modes {
                let (g, x) = gpu_with(&data);
                let mut pipe = if unified {
                    Pipe::with_shared_budget(g, mib * M, EvictionPolicy::Lru, 4)
                } else {
                    Pipe::new(g, mib * M - 4 * M, EvictionPolicy::Lru, 4)
                };
                let v = views(&mut pipe, x, N);
                pipe.finish().unwrap();
                for trial in 0..24 {
                    let evictions = pipe.model_evictions();
                    let (mut up, mut down, mut ns, mut peak, mut reserved) = (0, 0, 0, 0, 0);
                    for (j, weight) in weights.iter().enumerate() {
                        let args = [
                            arg(N / 2),
                            TensorBatch {
                                data: BufferView::from_slice(weight),
                                is_constant: true,
                                ..arg(N / 2)
                            },
                        ];
                        let g = graph.parse().unwrap();
                        let begin = Instant::now();
                        let result = pipe
                            .submit(
                                (j + 1) as u64,
                                g,
                                &args,
                                &[Some(v[j % 2].clone()), None],
                                &[None, Some([j as u8; 16])],
                                1,
                                6 * M,
                            )
                            .unwrap();
                        if !queued || j == 2 {
                            pipe.finish().unwrap();
                        }
                        ns += begin.elapsed().as_nanos();
                        up += result.resources.uploaded_bytes;
                        down += result.resources.downloaded_bytes;
                        // Original root + one output + all distinct weights.
                        let physical = 6 * M + pipe.cached_bytes();
                        if unified {
                            let mem = pipe.memory().unwrap();
                            assert_eq!(mem.live_bytes, physical);
                            assert!(result.resources.peak_bytes >= physical);
                            reserved = reserved.max(result.resources.peak_bytes);
                            assert!(mem.peak_bytes <= mib * M);
                        }
                        peak = peak.max(physical);
                        if trial == 0 || (trial == 23 && j == 2) {
                            let mut dst = vec![0f32; N / 2];
                            pipe.download_output(
                                &result.buffers[0],
                                &mut MutableBufferView::from_slice(&mut dst),
                            )
                            .unwrap();
                            let offset = (j % 2) * N / 4;
                            assert!(
                                dst.iter()
                                    .enumerate()
                                    .all(|(i, y)| *y == data[offset + i] + weight[i])
                            );
                        }
                        drop(result);
                    }
                    #[cfg(target_os = "macos")]
                    tensor_engine_metal::flush_timeline();
                    if trial >= 3 {
                        println!(
                            "budget,{queued},{unified},{mib},{trial},{ns},{up},{down},{},{peak},{reserved}",
                            pipe.model_evictions() - evictions
                        );
                    }
                }
                drop(v);
                pipe.set_budget(0);
                assert_eq!(pipe.cached_bytes(), 0);
                if unified {
                    assert_eq!(pipe.memory().unwrap().live_bytes, 0);
                }
            }
        }
    }
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
fn budget_pressure_reclaims_only_completed_outputs() {
    let (g, x) = gpu_with(&[1., 2., 3., 4.]);
    let mut p = Pipe::with_shared_budget(g, 32, EvictionPolicy::Lru, 2);
    let submit = |p: &mut Pipe| {
        p.submit(
            1,
            "(graph (per_row x Float32) (output (add x x)))"
                .parse()
                .unwrap(),
            &[arg(4)],
            &[Some(x.clone())],
            &[],
            1,
            32,
        )
    };
    let first = submit(&mut p).unwrap();
    assert!(matches!(submit(&mut p),Err(e) if e.code()==ErrorCode::ResourceExhausted));
    assert_eq!(p.memory().unwrap().live_bytes, 32);
    drop(first);
    assert_eq!(p.memory().unwrap().live_bytes, 16);
    drop(submit(&mut p).unwrap());
    assert_eq!(p.memory().unwrap().pending_bytes, 16);
    // Pass a released reservation to a later GPU write without
    // requiring the caller to wait or adjust its budget.
    drop(submit(&mut p).unwrap());
    let m = p.memory().unwrap();
    assert_eq!((m.live_bytes, m.pending_bytes, m.peak_bytes), (16, 16, 32));
    drop(x);
    assert_eq!(p.memory().unwrap().pending_bytes, 32);
    p.finish().unwrap();
    assert_eq!(p.memory().unwrap().allocations, 0);
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
#[allow(clippy::arc_with_non_send_sync)]
fn compact_export_needs_space_beyond_its_owner() {
    let mut g = Gpu::new().unwrap();
    let x = Arc::new(
        Device::upload(&mut g, BufferView::from_slice(&[0u8, 1, 2, 3, 4, 5, 6, 7])).unwrap(),
    );
    let mut p = Pipe::with_shared_budget(g, 10, EvictionPolicy::Lru, 2);
    for budget in [10, 11] {
        p.set_budget(budget);
        let result = p.submit(
            0,
            "(graph (per_row x UInt8) (output (slice x 0 1 3)))"
                .parse()
                .unwrap(),
            &[TensorBatch {
                descriptor: TensorDescriptor::new(DType::UInt8, [8]),
                ..arg(8)
            }],
            &[Some(x.clone())],
            &[],
            1,
            11,
        );
        if budget == 10 {
            assert!(matches!(result,Err(e) if e.code()==ErrorCode::ResourceExhausted));
            assert_eq!(p.memory().unwrap().peak_bytes, 8);
        } else {
            assert_eq!(result.unwrap().resources.peak_bytes, 11);
        }
    }
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
fn only_a_fresh_upload_can_become_the_binary_result() {
    let (g, x) = gpu_with(&[1., 2., 3., 4., 5., 6., 7., 8.]);
    let mut pipe = Pipe::with_shared_budget(g, 48, EvictionPolicy::Lru, 4);
    let v = views(&mut pipe, x, 8);
    pipe.finish().unwrap();
    let weight = [2f32, 3., 4., 5.];
    let args = [
        arg(4),
        TensorBatch {
            data: BufferView::from_slice(&weight),
            is_constant: true,
            ..arg(4)
        },
    ];
    for (expr, expected) in [
        ("(mul w a)", [6., 12., 20., 30.]),
        ("(add a w)", [5., 7., 9., 11.]),
    ] {
        // Re-submit with the same key. A cached overwritten weight
        // would corrupt the second result.
        for _ in 0..2 {
            let g = format!("(graph (per_row a Float32) (shared w Float32) (output {expr}))");
            let out = pipe
                .submit(
                    1,
                    g.parse().unwrap(),
                    &args,
                    &[Some(v[1].clone()), None],
                    &[None, Some([1; 16])],
                    1,
                    48,
                )
                .unwrap();
            assert_eq!(out.resources.uploaded_bytes, 16);
            assert_eq!(out.resources.peak_bytes, 48);
            assert_eq!(pipe.cached_bytes(), 0);
            assert_eq!(pipe.memory().unwrap().allocations, 2);
            let mut data = [0f32; 4];
            pipe.download_output(
                &out.buffers[0],
                &mut MutableBufferView::from_slice(&mut data),
            )
            .unwrap();
            assert_eq!(data, expected);
        }
    }
    let mut data = [0f32; 4];
    pipe.download_output(&v[0], &mut MutableBufferView::from_slice(&mut data))
        .unwrap();
    assert_eq!(data, [1., 2., 3., 4.]);
    // A broadcast weight is smaller than the output and must stay separate.
    let graph = "(graph (per_row a Float32) (shared w Float32) (output (add a w)))";
    let small = TensorBatch {
        data: BufferView::from_slice(&weight[..1]),
        is_constant: true,
        ..arg(1)
    };
    let result = pipe.submit(
        2,
        graph.parse().unwrap(),
        &[arg(4), small],
        &[Some(v[0].clone()), None],
        &[None, Some([2; 16])],
        1,
        36,
    );
    assert!(matches!(result, Err(e) if e.code() == ErrorCode::ResourceExhausted));
    drop(v);
    assert_eq!(pipe.memory().unwrap().allocations, 0);
}
