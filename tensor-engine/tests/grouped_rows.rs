//! Compare resident grouping against reading IDs to assemble per-group products.
#![cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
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
            compare(t, k, n, broadcast);
        }
    }
}

fn compare(t: usize, k: usize, n: usize, broadcast: bool) {
    let (e, c) = (8, 2);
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
    for mode in ["host", "device", "invalid", "retry"] {
        let mut times = Vec::new();
        let mut err = 0f32;
        let mut traffic = (0, 0);
        let reps = if mode == "invalid" || mode == "retry" {
            1
        } else {
            14
        };
        let bad = if mode == "invalid" {
            let mut invalid = ids.clone();
            invalid[pairs - 1] = u32::MAX;
            #[allow(clippy::arc_with_non_send_sync)]
            Some(Arc::new(
                Device::upload(&mut gpu, BufferView::from_slice(&invalid)).unwrap(),
            ))
        } else {
            None
        };
        for rep in 0..reps {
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
                buffers.push(Some(bad.as_ref().unwrap_or(&indices).clone()));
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
            times.push(start.elapsed().as_nanos());
            if mode == "invalid" {
                assert_eq!(result.err().unwrap().code(), ErrorCode::IndexOutOfRange);
                continue;
            }
            let out = result.unwrap();
            let r = session.resources();
            traffic = (r.uploaded_bytes, r.downloaded_bytes + down);
            assert_eq!(
                traffic,
                if mode == "host" {
                    (8 * pairs, 4 * pairs)
                } else {
                    (0, 0)
                }
            );
            drop(session);
            if rep + 1 == reps {
                let mut actual = vec![0f32; pairs * n];
                gpu.download_output(&out[0], &mut MutableBufferView::from_slice(&mut actual))
                    .unwrap();
                for (a, b) in actual.iter().zip(&reference) {
                    let diff = (a - b).abs();
                    assert!(diff < 1e-4, "{a} vs {b}");
                    err = err.max(diff);
                }
            }
        }
        if reps > 1 {
            times[3..].sort_unstable();
            println!(
                "rows,{t},{k},{n},{broadcast},{mode},{},{},{},{err}",
                times[8], traffic.0, traffic.1
            );
        }
    }
}
