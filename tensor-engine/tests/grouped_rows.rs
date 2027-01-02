//! Compare resident grouping against reading IDs to assemble per-group products.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
use tensor_engine_ir::{Cardinality, Dim, GraphBuilder, ShapeConstraint, TensorType};
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{Device, DeviceSession};

#[test]
#[ignore = "requires a GPU"]
fn compare_grouped_rows() {
    for (t, k, n) in [(5, 13, 35), (32, 1024, 512), (128, 256, 1024)] {
        for broadcast in [true, false] {
            compare(t, 2, k, n, broadcast, true);
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn grouped_route_boundaries_and_direct_fallback() {
    for pairs in [1, 8, 9, 31, 32, 33, 63, 64, 65] {
        compare(pairs, 1, 13, 35, true, false);
    }
    compare(1, 9, 13, 35, false, false);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires CUDA"]
fn grouped_vector_tiles_and_scalar_tails() {
    for n in [60, 63, 64, 65, 68, 124, 128, 132] {
        for broadcast in [true, false] {
            // Two complete routing windows plus a partial one, with
            // repeated IDs, an invalid final choice and a valid retry.
            compare(23, 3, 17, n, broadcast, false);
        }
    }
}

fn compare(t: usize, c: usize, k: usize, n: usize, broadcast: bool, timed: bool) {
    let e = 8;
    let pairs = t * c;
    let data = |len: usize| {
        (0..len)
            .map(|j| ((j * 7919) % 1009) as f32 / 1009. - 0.5)
            .collect::<Vec<_>>()
    };
    let x = data(if broadcast { t * k } else { pairs * k });
    let w = data(e * k * n);
    // Uneven groups, repeated IDs within a row and an empty last group.
    let ids: Vec<_> = (0..pairs)
        .map(|i| if i % 4 < 2 { 0 } else { (i % (e - 1)) as u32 })
        .collect();
    let row = |i: usize| if broadcast { i / c } else { i };
    let mut gpu = Gpu::new().unwrap();
    #[allow(clippy::arc_with_non_send_sync)]
    let mut upload = |bytes| Arc::new(Device::upload(&mut gpu, bytes).unwrap());
    let features = upload(BufferView::from_slice(&x));
    let weights = upload(BufferView::from_slice(&w));
    let indices = upload(BufferView::from_slice(&ids));
    let mut reference = vec![0f32; pairs * n];
    for (i, &id) in ids.iter().enumerate() {
        for j in 0..k {
            for col in 0..n {
                reference[i * n + col] += x[row(i) * k + j] * w[(id as usize * k + j) * n + col];
            }
        }
    }
    // Rotate the three modes over the same input allocations. Direct is
    // the previous CUDA path and a new per-pair control on Metal.
    let modes = ["host", "direct", "auto"];
    let mut times: [Vec<u128>; 3] = Default::default();
    let mut errors = [0f32; 3];
    let mut traffic = [(0, 0); 3];
    let mut peaks = [0; 3];
    let mut dispatches = [0; 3];
    let reps = if timed { 14 } else { 1 };
    let mut invalid = ids.clone();
    invalid[pairs - 1] = u32::MAX;
    let bad = upload(BufferView::from_slice(&invalid));
    for rep in 0..reps + 2 {
        let check_invalid = rep == reps;
        for j in 0..3 {
            let i = (rep + j) % 3;
            let mode = modes[i];
            if mode == "host" && rep >= reps {
                continue;
            }
            gpu = gpu.with_grouped_rows(mode == "auto");
            let before = gpu.grouped_row_dispatches();
            let start = Instant::now();
            let mut b = GraphBuilder::new();
            let mut types = Vec::new();
            let mut input = |b: &mut GraphBuilder, dtype, shape: Vec<usize>, card| {
                types.push(TensorDescriptor::new(dtype, shape));
                b.input(TensorType::new(dtype, ShapeConstraint::Unknown), card)
            };
            let rows = input(
                &mut b,
                DType::Float32,
                vec![x.len() / k, k],
                Cardinality::PerRow,
            );
            let bank = input(&mut b, DType::Float32, vec![e, k, n], Cardinality::Shared);
            let mut buffers = vec![Some(features.clone()), Some(weights.clone())];
            let mut host = Vec::<Vec<u32>>::new();
            let mut down = 0;
            let y = if mode == "host" {
                let mut routes = vec![0u32; pairs];
                gpu.download_output(&indices, &mut MutableBufferView::from_slice(&mut routes))
                    .unwrap();
                down = 4 * pairs;
                let mut groups = vec![Vec::new(); e];
                for (i, id) in routes.into_iter().enumerate() {
                    groups[id as usize].push(i);
                }
                let mut inverse = vec![0u32; pairs];
                let mut rank = 0;
                let mut parts = Vec::new();
                for (group, slots) in groups.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
                    for &i in slots {
                        inverse[i] = rank;
                        rank += 1;
                    }
                    host.push(slots.iter().map(|&i| row(i) as u32).collect());
                    let idx = input(
                        &mut b,
                        DType::UInt32,
                        vec![slots.len()],
                        Cardinality::PerRow,
                    );
                    let a = b.gather(rows, idx, 0).unwrap();
                    let matrix = b.slice(bank, 0, group, 1).unwrap();
                    let matrix = b.reshape(matrix, [Dim::Fixed(k), Dim::Fixed(n)]).unwrap();
                    parts.push(b.matmul(a, matrix).unwrap());
                }
                let joined = b.concat_many(&parts, 0).unwrap();
                host.push(inverse);
                let order = input(&mut b, DType::UInt32, vec![pairs], Cardinality::PerRow);
                buffers.resize(2 + host.len(), None);
                b.gather(joined, order, 0).unwrap()
            } else {
                buffers.push(Some(if check_invalid {
                    bad.clone()
                } else {
                    indices.clone()
                }));
                let idx = input(&mut b, DType::UInt32, vec![t, c], Cardinality::PerRow);
                let rows = b
                    .reshape(
                        rows,
                        [t, if broadcast { 1 } else { c }, 1, k].map(Dim::Fixed),
                    )
                    .unwrap();
                let product = b.grouped_matmul(rows, bank, idx).unwrap();
                b.reshape(product, [pairs, n].map(Dim::Fixed)).unwrap()
            };
            let g = b.finish([y]).unwrap();
            let resolved = g.resolve(&types).unwrap();
            let args: Vec<_> = types
                .iter()
                .enumerate()
                .map(|(i, ty)| TensorBatch {
                    descriptor: ty.clone(),
                    rows: 1,
                    is_constant: i == 1,
                    data: if i >= 2 && mode == "host" {
                        BufferView::from_slice(&host[i - 2])
                    } else {
                        BufferView::from_bytes(&[])
                    },
                })
                .collect();
            let mut session = DeviceSession::new(&mut gpu);
            let result =
                session.execute_batch_resident(&resolved, &args, &buffers, &[], 1, 512 << 20);
            let ns = start.elapsed().as_nanos();
            let grouped = mode == "auto" && pairs > c && e * pairs.div_ceil(32) < pairs;
            let launched = session.device().grouped_row_dispatches() - before;
            assert_eq!(launched, u64::from(grouped), "mode={mode},pairs={pairs}");
            if check_invalid {
                assert_eq!(result.err().unwrap().code(), ErrorCode::IndexOutOfRange);
                continue;
            }
            let out = result.unwrap();
            let r = session.resources();
            if rep < reps {
                times[i].push(ns);
                peaks[i] = peaks[i].max(r.peak_bytes);
                dispatches[i] = launched;
                traffic[i] = (r.uploaded_bytes, r.downloaded_bytes + down);
            }
            assert_eq!(
                (r.uploaded_bytes, r.downloaded_bytes + down),
                if mode == "host" {
                    (8 * pairs, 4 * pairs)
                } else {
                    (0, 0)
                }
            );
            drop(session);
            if rep + 1 >= reps {
                let mut actual = vec![0f32; pairs * n];
                gpu.download_output(&out[0], &mut MutableBufferView::from_slice(&mut actual))
                    .unwrap();
                for (a, b) in actual.iter().zip(&reference) {
                    let diff = (a - b).abs();
                    assert!(diff < 1e-4, "{a} vs {b}");
                    errors[i] = errors[i].max(diff);
                }
            }
        }
    }
    if timed {
        for (i, mode) in modes.into_iter().enumerate() {
            times[i][3..].sort_unstable();
            println!(
                "rows,{t},{k},{n},{broadcast},{mode},{},{},{},{},{},{}",
                times[i][8], traffic[i].0, traffic[i].1, errors[i], peaks[i], dispatches[i]
            );
        }
    }
}

/// Generate indices on the GPU, use them twice, and read only the final
/// product. A new set of scores must change the routing on the next call.
#[test]
#[ignore = "requires a GPU"]
#[allow(clippy::arc_with_non_send_sync)]
fn generated_indices_feed_two_products() {
    let mut gpu = Gpu::new().unwrap();
    const T: usize = 17;
    const K: usize = 32;
    const E: usize = 8;
    let text = "(graph (per_row x Float32) (shared w Float32) (per_row scores Float32)
        (let* ((ids (top_k_indices scores 2))
               (first (matmul x (gather w ids 0))))
        (output (matmul first (gather w ids 0)))))";
    let graph: tensor_engine_ir::Graph = text.parse().unwrap();
    let desc = [vec![T, 1, 1, K], vec![E, K, K], vec![T, E]]
        .map(|s| TensorDescriptor::new(DType::Float32, s));
    let resolved = graph.resolve(&desc).unwrap();
    let args: [_; 3] = std::array::from_fn(|i| TensorBatch {
        descriptor: desc[i].clone(),
        data: BufferView::from_bytes(&[]),
        rows: 1,
        is_constant: i == 1,
    });
    let x: Vec<_> = (0..T * K).map(|i| (i + 1) as f32).collect();
    let mut w = vec![0f32; E * K * K];
    for id in 0..E {
        for j in 0..K {
            w[(id * K + j) * K + j] = (id + 1) as f32;
        }
    }
    let [rows, bank] =
        [&x, &w].map(|v| Arc::new(Device::upload(&mut gpu, BufferView::from_slice(v)).unwrap()));
    let mut cases = vec![];
    for shift in [0, 3, 0] {
        let mut scores = vec![0f32; T * E];
        let mut expected = Vec::new();
        for t in 0..T {
            for (rank, id) in [(t + shift) % 6, (t + shift + 1) % 6]
                .into_iter()
                .enumerate()
            {
                scores[t * E + id] = (2 - rank) as f32;
                expected.extend(
                    x[t * K..][..K]
                        .iter()
                        .map(|a| a * ((id + 1) * (id + 1)) as f32),
                );
            }
        }
        let score = Arc::new(Device::upload(&mut gpu, BufferView::from_slice(&scores)).unwrap());
        let before = gpu.grouped_row_dispatches();
        let mut session = DeviceSession::new(&mut gpu);
        let out = session
            .execute_batch_resident(
                &resolved,
                &args,
                &[Some(rows.clone()), Some(bank.clone()), Some(score.clone())],
                &[],
                1,
                1 << 20,
            )
            .unwrap();
        assert_eq!(session.device().grouped_row_dispatches() - before, 2);
        let r = session.resources();
        assert_eq!((r.uploaded_bytes, r.downloaded_bytes), (0, 0));
        drop(session);
        let mut actual = vec![0f32; expected.len()];
        gpu.download_output(&out[0], &mut MutableBufferView::from_slice(&mut actual))
            .unwrap();
        assert_eq!(actual, expected);
        cases.push((score, expected));
    }

    // Alternate GPU-generated routes with no changes to the plan signature.
    // Only the output is downloaded. The second score buffer must not use
    // indices from the first invocation.
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let mut pipe = ResidentPipeline::new(gpu, 1 << 20, EvictionPolicy::Lru, 2)
        .with_batch_stages()
        .with_fusion();
    for (score, expected) in cases {
        let out = pipe
            .submit(
                1,
                text.parse().unwrap(),
                &args,
                &[Some(rows.clone()), Some(bank.clone()), Some(score)],
                &[],
                1,
                1 << 20,
            )
            .unwrap();
        assert_eq!(
            (out.resources.uploaded_bytes, out.resources.downloaded_bytes),
            (0, 0)
        );
        let mut actual = vec![0f32; expected.len()];
        pipe.download_output(
            &out.buffers[0],
            &mut MutableBufferView::from_slice(&mut actual),
        )
        .unwrap();
        assert_eq!(actual, expected);
    }
    assert_eq!((pipe.plan_hits(), pipe.resolution_hits()), (2, 2));
}
