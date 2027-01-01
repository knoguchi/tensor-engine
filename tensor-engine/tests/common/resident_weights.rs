//! Both controls consume the same GPU TopK and return the same resident product.
use super::*;
use std::sync::Arc;
use tensor_engine_runtime::Device as Backend;

#[test]
#[ignore = "requires a GPU"]
fn boundaries() {
    let mut gpu = Device::new().unwrap();
    for count in [1, 31, 32, 33, 255, 256, 257, 4097, 16385] {
        let choices = [
            u32::MAX - 1,
            8192,
            8191,
            0,
            31,
            32,
            4095,
            4096,
            1000000,
            8192,
        ];
        let ids: Vec<_> = choices.into_iter().cycle().take(count).collect();
        let buf = Backend::upload(&mut gpu, BufferView::from_slice(&ids)).unwrap();
        let (unique, ranks) = gpu.compact_indices(&buf, count, u32::MAX as usize).unwrap();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(unique, sorted);
        let mut actual = vec![0u32; count];
        gpu.download_output(&ranks, &mut MutableBufferView::from_slice(&mut actual))
            .unwrap();
        for (&id, rank) in ids.iter().zip(actual) {
            assert_eq!(unique[rank as usize], id);
        }
        assert!(gpu.compact_indices(&buf, count + 1, 32).is_err());
        assert_eq!(
            gpu.compact_indices(&buf, count, 8192).err().unwrap().code(),
            ErrorCode::IndexOutOfRange
        );
    }
}

#[test]
#[ignore = "requires GPU and disk-backed storage"]
fn compare_resident_weights() {
    compare(&[
        (32, 2, 16),
        (32, 8, 4),
        (32, 8, 1),
        (32, 32, 1),
        (512, 8, 4),
        (2048, 8, 4),
    ]);
}

#[test]
#[ignore = "requires GPU and disk-backed storage"]
fn large_requests() {
    compare(&[(8192, 8, 4), (16384, 8, 4)]);
}

#[allow(clippy::arc_with_non_send_sync)]
fn compare(cases: &[(usize, usize, usize)]) {
    let mut gpu = Device::new().unwrap().with_grouped_rows(true);
    let file = bank_file();
    let select: Graph = "(graph (per_row scores Float32) (output (top_k_indices scores 2)))"
        .parse()
        .unwrap();
    let product: Graph = "(graph (per_row x Float32) (shared bank Float32) (per_row ids UInt32)
        (output (matmul x (gather bank ids 0))))"
        .parse()
        .unwrap();
    let bank = TensorDescriptor::new(DType::Float32, [E, K, N]);
    let budget = 64 << 20;
    for &(rows, unique, step) in cases {
        let ids: Vec<_> = (0..2 * rows)
            .map(|i| ((i * 13 % unique) * step) as u32)
            .collect();
        let mut scores = vec![0f32; rows * E];
        for (i, &id) in ids.iter().enumerate() {
            scores[i / 2 * E + id as usize] = (2 - i % 2) as f32;
        }
        let types = [TensorDescriptor::new(DType::Float32, [rows, E])];
        let route = select.resolve(&types).unwrap();
        let input = TensorBatch {
            descriptor: types[0].clone(),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(&scores),
        };
        let mut router = DeviceSession::new(&mut gpu);
        let resident = router
            .execute_batch_resident(&route, &[input], &[None], &[], 1, budget)
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(router.resources().downloaded_bytes, 0);
        drop(router);
        // Repeated vectors keep the independent CPU reference small.
        let x: Vec<_> = (0..rows * K)
            .map(|i| (((i % (K * 16)) * 17 % 29) as f32 - 14.) / 16.)
            .collect();
        let features = Arc::new(Backend::upload(&mut gpu, BufferView::from_slice(&x)).unwrap());
        let mut reference = vec![0f32; 32 * N];
        for (p, &id) in ids[..32].iter().enumerate() {
            for k in 0..K {
                for j in 0..N {
                    reference[p * N + j] += x[p / 2 * K + k] * weight(id as usize, k * N + j);
                }
            }
        }
        let types = [
            TensorDescriptor::new(DType::Float32, [rows, 1, 1, K]),
            TensorDescriptor::new(DType::Float32, [unique, K, N]),
            TensorDescriptor::new(DType::UInt32, [rows, 2]),
        ];
        let resolved = product.resolve(&types).unwrap();
        let work = 4 * (ids.len() + ids.len().min(E) + 1);
        let mut check = WeightBlocks::new(
            WeightFile::new(file.try_clone().unwrap(), 0),
            1,
            bank.clone(),
            CACHE,
        )
        .unwrap();
        for (stage, scratch) in [(unique * B - 1, work), (unique * B, work - 1)] {
            assert_eq!(
                check
                    .select_resident(&mut gpu, &resident, ids.len(), stage, scratch)
                    .unwrap_err()
                    .code(),
                ErrorCode::ResourceExhausted
            );
            assert_eq!(check.cached_bytes(), 0);
        }
        for state in ["cold", "warm", "retry"] {
            for trial in 0..8 {
                for i in 0..2 {
                    let device = (trial + i) % 2 == 1;
                    let fault = Fault {
                        file: WeightFile::new(file.try_clone().unwrap(), 0),
                        fail: (state == "retry").then_some(unique / 2 * step * B),
                    };
                    let mut cache = WeightBlocks::new(fault, 1, bank.clone(), CACHE).unwrap();
                    if state != "cold" {
                        let first =
                            cache.select_resident(&mut gpu, &resident, ids.len(), unique * B, work);
                        if state == "retry" {
                            assert_eq!(first.unwrap_err().code(), ErrorCode::InvalidBuffer);
                        } else {
                            first.unwrap();
                        }
                    }
                    let hits = cache.cached_bytes() / B;
                    disk::prepare(&file);
                    memory::reset_peaks();
                    let before = disk::read_bytes();
                    let start = Instant::now();
                    let host;
                    let compact;
                    let (data, ranks, read, up, down, scratch) = if device {
                        compact = cache
                            .select_resident(&mut gpu, &resident, ids.len(), unique * B, work)
                            .unwrap();
                        assert_eq!(compact.descriptor, types[1]);
                        assert_eq!(compact.hits, hits);
                        (
                            compact.data(),
                            compact.indices.clone(),
                            compact.read_bytes,
                            0,
                            compact.index_download_bytes,
                            compact.index_device_bytes,
                        )
                    } else {
                        let mut raw = vec![0u32; ids.len()];
                        gpu.download_output(
                            &resident,
                            &mut MutableBufferView::from_slice(&mut raw),
                        )
                        .unwrap();
                        host = cache.select(&raw, unique * B).unwrap();
                        assert_eq!(host.hits, hits);
                        let ranks = Arc::new(
                            Backend::upload(&mut gpu, BufferView::from_slice(&host.indices))
                                .unwrap(),
                        );
                        (
                            host.data(),
                            ranks,
                            host.read_bytes,
                            4 * ids.len(),
                            4 * ids.len(),
                            0,
                        )
                    };
                    let select_ns = start.elapsed().as_nanos();
                    let physical = disk::read_bytes() - before;
                    let start = Instant::now();
                    let inputs = [0, 1, 2].map(|j| TensorBatch {
                        descriptor: types[j].clone(),
                        rows: 1,
                        is_constant: j == 1,
                        data: if j == 1 {
                            data
                        } else {
                            BufferView::from_bytes(&[])
                        },
                    });
                    let mut session = DeviceSession::new(&mut gpu);
                    let outputs = session
                        .execute_batch_resident(
                            &resolved,
                            &inputs,
                            &[Some(features.clone()), None, Some(ranks)],
                            &[],
                            1,
                            budget,
                        )
                        .unwrap();
                    let stats = session.resources();
                    let peak = stats.peak_bytes;
                    assert_eq!(stats.uploaded_bytes, unique * B);
                    assert_eq!(stats.downloaded_bytes, 0);
                    drop(session);
                    let mut actual = vec![f32::NAN; rows * 2 * N];
                    gpu.download_output(
                        &outputs[0],
                        &mut MutableBufferView::from_slice(&mut actual),
                    )
                    .unwrap();
                    let ns = select_ns + start.elapsed().as_nanos();
                    assert!(actual.chunks_exact(reference.len()).all(|v| v == reference));
                    assert_eq!(read, (unique - hits) * B);
                    assert_eq!(
                        down,
                        if device {
                            4 * (unique + 1)
                        } else {
                            4 * ids.len()
                        }
                    );
                    if trial > 0 {
                        let path = if device { "resident" } else { "host" };
                        let host_peak = memory::peak(Space::Host);
                        let result = actual.len() * 4;
                        let total_up = up + unique * B;
                        let total_down = down + result;
                        let input_bytes = 4 * (ids.len() + x.len());
                        let live_peak = (peak + 4 * ids.len()).max(input_bytes + scratch);
                        println!(
                            "resident246,{rows},{unique},{step},{state},{path},{trial},{ns},{select_ns},{read},{physical},{total_up},{total_down},{host_peak},{live_peak},{scratch},{peak}"
                        );
                    }
                }
            }
        }
    }
}
